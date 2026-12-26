import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from data import DATASETS, make_split, read_data
from guidance import refresh, update_pools
from model import Classifier, average, contrastive, snapshot, view


def obs_loss(p, negative, rate):
    s = (rate * (1 - p)).clamp(1e-6, 1 - 1e-6)
    return -torch.where(negative, s.log(), torch.log1p(-s)).mean()


def ratio_step(net, opt, raw, ids, hospital, cfg):
    net.eval()
    blocks = ids.split(cfg["batch_size"])
    a = hospital.query
    target = 1 - hospital.negative.sum() / (hospital.rate * len(ids))
    with torch.no_grad():
        mean = sum(net(view(raw[ix])).softmax(1)[:, a].sum() for ix in blocks) / len(ids)
    coeff = cfg["lambda_ratio"] * (mean - target).sign() / len(ids)
    opt.zero_grad(set_to_none=True)
    for ix in blocks:
        (coeff * net(view(raw[ix])).softmax(1)[:, a].sum()).backward()
    opt.step()
    net.train()
    return float((mean - target).abs())


def local(net, state, raw, h, cfg, q, soft_weight):
    net.load_state_dict(state)
    net.train()
    ids = torch.as_tensor(h.ids, device=raw.device)
    negative = torch.as_tensor(h.negative, device=raw.device)
    opt = torch.optim.SGD(net.parameters(), lr=cfg["lr"], momentum=cfg["momentum"],
                          weight_decay=cfg["decay"])
    beta = cfg["lambda_contrast"]
    for _ in range(cfg["epochs"]):
        order = torch.randperm(len(ids), device=ids.device)
        for ix in order.split(cfg["batch_size"]):
            x = raw[ids[ix]]
            mask = negative[ix]
            opt.zero_grad(set_to_none=True)
            augmented_logits = None
            if len(ix) > 1:
                combined = torch.cat((view(x), view(x, .10))).contiguous(memory_format=torch.channels_last)
                out, z = net(combined, project=True)
                logits = out[:len(x)]
                augmented_logits = out[len(x):]
                aux = beta * contrastive(z[:len(x)], z[len(x):], cfg["contrast_temperature"])
            else:
                logits = net(view(x))
                aux = 0
            p = logits.softmax(1)[:, h.query]
            loss = obs_loss(p, mask, h.rate)
            if augmented_logits is not None:
                augmented = augmented_logits.softmax(1)[:, h.query]
                loss = (loss + obs_loss(augmented, mask, h.rate)) / 2
            if q is not None:
                targets, accepted, confidence = q
                keep = accepted[ix]
                if keep.any():
                    soft = -(targets[ix][keep] * logits[keep].log_softmax(1)).sum(1)
                    if confidence is not None:
                        soft = soft * confidence[ix][keep]
                    loss = loss + soft_weight * soft.mean()
            (loss + aux).backward()
            opt.step()
        if cfg["lambda_ratio"]:
            ratio_step(net, opt, raw, ids, h, cfg)
    return snapshot(net)


@torch.no_grad()
def evaluate(net, xt, yt, test_ix, hospitals, device):
    net.eval()
    raw = torch.as_tensor(xt, device=device)
    totals = Counter()
    nq = []
    denoms = []
    classes = int(yt.max()) + 1
    confusion = np.zeros((classes, classes), dtype=np.int64)
    for h, ix in zip(hospitals, test_ix):
        ids = torch.as_tensor(ix, device=device)
        pred = torch.cat([net(view(raw[part])).argmax(1) for part in ids.split(256)]).cpu().numpy()
        y = yt[ix]
        np.add.at(confusion, (y, pred), 1)
        ok = pred == y
        other = y != h.query
        totals.update({"correct": int(ok.sum()), "total": len(ix)})
        denoms.append(int(other.sum()))
        if other.any():
            nq.append(float(ok[other].mean()))
    return {"acc": totals["correct"]/totals["total"], "nq_acc": float(np.mean(nq)),
            "nq_denominators": denoms, "class_ids": list(range(classes)),
            "prediction_histogram": confusion.sum(axis=0).tolist(),
            "confusion_true_by_predicted": confusion.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, default="pathmnist")
    parser.add_argument("--alpha", type=float, choices=(.25, .5, .75), default=.5)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Run a tiny synthetic CPU example")
    args = parser.parse_args()
    cfg = json.loads((Path(__file__).parent / "configs" / (args.dataset + ".json")).read_text())
    seed = cfg["seed"]
    if args.smoke:
        cfg.update(clients=3, train_per_client=25, test_per_client=10, query_fraction=.2,
                   warmup=1, refresh=1, rounds=2, epochs=1, min_cluster=3)
        rng = np.random.default_rng(seed)
        x = rng.integers(256, size=(180, 28, 28, 3), dtype=np.uint8)
        y = np.arange(180) % 3
        xt, yt = x[120:], y[120:]
        x, y = x[:120], y[:120]
        device = torch.device("cpu")
    else:
        if not args.data:
            parser.error("Supply --data or use --smoke")
        x, y, xt, yt = read_data(args.data, args.dataset, cfg["split_policy"])
        y, yt = y.ravel(), yt.ravel()
        device = torch.device("cuda")

    hospitals, test_ix, _ = make_split(y, yt, cfg, seed, args.alpha)
    classes = int(y.max()) + 1
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    raw = torch.as_tensor(x, device=device)
    net = Classifier(classes).to(device=device, memory_format=torch.channels_last)
    state = snapshot(net)
    sizes = [len(h.ids) for h in hospitals]
    pools = [{} for h in hospitals]
    targets = audit = previous = None
    for step in range(1, cfg["rounds"] + 1):
        since = step - cfg["warmup"] - 1
        if since >= 0 and since % cfg["refresh"] == 0:
            targets, audit, info = refresh(net, state, clients, hospitals, raw, pools,
                                           cfg, seed + step, classes, previous)
            previous = info.get("standard_by_class")
        local_cfg = cfg
        if since < 0 and args.alpha in cfg.get("auxiliary_warmup_alphas", []):
            local_cfg = {**cfg, **cfg["auxiliary_weights"]}
        weight = cfg["lambda_soft"] * min(1, max(0, (since + 1) / cfg["soft_ramp"]))
        clients = [local(net, state, raw, h, local_cfg, targets[i] if targets else None, weight)
                   for i, h in enumerate(hospitals)]
        state = average(clients, sizes)
        if audit is not None and (since + 1) % cfg["refresh"] == 0:
            update_pools(hospitals, pools, audit, cfg)
        print(f"Round {step} complete", flush=True)
    net.load_state_dict(state)
    scores = evaluate(net, xt, yt, test_ix, hospitals, device)
    print(json.dumps({"synthetic": args.smoke, **scores}))


if __name__ == "__main__":
    main()
