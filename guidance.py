"""Versioned cycle guidance. Per-image features and pool records remain local."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
import torch
from torch.nn import functional as F

from model import view


@dataclass
class Record:
    label: int
    weight: float
    state: str
    successes: int = 0
    failures: int = 0
    supplemental: bool = False


def condition(pred, negative, a, rate):
    factor = torch.full_like(pred, 1 - rate)
    factor[:, a] = 1
    factor[negative] = 1
    factor[negative, a] = 0
    q = pred * factor
    return q / q.sum(1, keepdim=True).clamp_min(1e-12)


SOFT_THRESHOLDS = (None, .60, .65, .70, .75, .80)


def cluster_route(z, group, allowed, center, reliability, hweight, query_ids, cfg, seed, diagnostics):
    route = hweight.expand(len(group), -1).clone()
    n_clusters = min(cfg["clusters"], len(group) // cfg["min_cluster"])
    if n_clusters < 2 or int(allowed.sum()) < 2:
        return route
    km = KMeans(n_clusters=n_clusters, n_init=10, max_iter=100, tol=1e-4,
                random_state=seed % (2**32)).fit(z[group].cpu().numpy())
    for g, point in enumerate(km.cluster_centers_):
        members = torch.as_tensor(km.labels_ == g, device=z.device)
        count = int(members.sum())
        if count < cfg["min_cluster"] or np.linalg.norm(point) <= 1e-6:
            continue
        diagnostics[0] += count
        sim = center @ F.normalize(torch.as_tensor(point, device=z.device), dim=0)
        cand = sim.masked_fill(~allowed, -torch.inf).argsort(descending=True)[:cfg["route_classes"]]
        cand = cand[allowed[cand] & (sim[cand] >= cfg["route_similarity"])]
        match = query_ids[:, None] == cand
        boost = (match * reliability[cand]).sum(1)
        weights = hweight * (1 + cfg["route_boost"] * boost)
        weights /= weights.sum()
        if not torch.allclose(weights, hweight):
            member_ids = members.nonzero().flatten()
            route.index_copy_(0, member_ids, weights.expand(count, -1))
            diagnostics[1] += count
    return route


def weak_class_supplement(result, candidates, current, diagnostics, cfg):
    """Allocate a class budget by client counts; rank images within each client."""
    weak = [c for c, n in enumerate(current)
            if n < cfg["weak_trigger"]]
    added = [0] * len(current)
    for c in weak:
        local_ids = [(eligible & (top == c)).nonzero().flatten()
                     for eligible, top, score, flip, neg in candidates]
        sizes = np.array([len(ids) for ids in local_ids])
        total = int(sizes.sum())
        if not total:
            continue
        budget = min(total, cfg["weak_cap"])
        quotas, remainders = np.divmod(budget * sizes, total)
        extra = budget - int(quotas.sum())
        quotas[np.argsort(-remainders, kind="stable")[:extra]] += 1
        for i, quota in enumerate(quotas):
            if not quota:
                continue
            eligible, top, score, flip, neg = candidates[i]
            ids = local_ids[i]
            picked = ids[score[ids].argsort(descending=True, stable=True)[:int(quota)]]
            _, gate, weights = result[i]
            gate[picked] = True
            weights[picked] = .5
            for suffix, mask in (("n", neg), ("u", ~neg)):
                diagnostics[f"flip_student_{suffix}"] += int((flip[picked] & mask[picked]).sum())
        added[c] = budget
    diagnostics["weak_classes"] = weak
    diagnostics["supplement_by_class"] = added
    diagnostics["standard_by_class"] = current


@torch.no_grad()
def refresh(net, global_state, snapshots, hospitals, raw, pools, cfg, seed, k, previous=None, paper_audit=None):
    device = raw.device
    batch = cfg.get("infer_batch_size", 256)
    net.load_state_dict(global_state)
    net.eval()

    def forward(ids, strength, features, view_seed):
        inputs = (view(raw[ix], strength, view_seed + offset) for offset, ix in enumerate(ids.split(batch)))
        if features:
            pairs = [net(x, features=True) for x in inputs]
            return torch.cat([p for p, _ in pairs]).float().softmax(1), torch.cat([z for _, z in pairs]).float()
        return torch.cat([net(x) for x in inputs]).float().softmax(1)

    z_all, summaries, global_views = [], [], []
    sums = torch.zeros(k, 2, 512, device=device)
    counts = torch.zeros(k, 2, device=device)
    pseudo = torch.zeros(k, 512, device=device)
    pw = torch.zeros(k, device=device)
    fallback_sum = torch.zeros_like(pseudo)
    provenance = [[] for _ in range(k)]
    for i, (h, pool) in enumerate(zip(hospitals, pools)):
        ids = torch.as_tensor(h.ids, device=device)
        neg = torch.as_tensor(h.negative, device=device)
        prob, z = forward(ids, 0, True, seed + i * 10000)
        alt_prob, alt_z = forward(ids, .10, True, seed + i * 10000)
        if paper_audit is not None or cfg.get("global_teacher", False):
            global_views.append((prob, alt_prob))
        z_all.append((z, alt_z))
        summaries.append((z.mean(0), prob.mean(0)))
        fallback_sum[h.query] += (condition(prob, neg, h.query, h.rate)[:, h.query:h.query+1] * z).sum(0)
        local_z, local_d = [], []
        for half, ix in enumerate(torch.arange(len(z), device=device).tensor_split(2)):
            v = z[ix].sum(0) - z[ix[neg[ix]]].sum(0) / h.rate
            d = len(ix) - int(neg[ix].sum()) / h.rate
            sums[h.query, half] += v
            counts[h.query, half] += d
            local_z.append(v)
            local_d.append(d)
        total = sum(local_d)
        v = sum(local_z)
        if total > 0 and v.norm() > 1e-6:
            provenance[h.query].append((F.normalize(v, dim=0), total))
        for ix, record in pool.items():
            if record.weight:
                pseudo[record.label] += record.weight * z[ix]
                pw[record.label] += record.weight

    residual = sums.sum(1)
    statistical = (counts.sum(1) > 0) & (residual.norm(dim=1) > 1e-6)
    stat = F.normalize(residual)
    agreement = F.cosine_similarity(sums[:, 0], sums[:, 1])
    fallback = ~statistical & (fallback_sum.norm(dim=1) > 1e-6)
    available = statistical | fallback
    reliability = ((agreement + 1) / 2).clamp(0, 1)
    for a, source in enumerate(provenance):
        if len(source) > 1:
            reliability[a] *= (sum((v @ stat[a]) * d for v, d in source) / sum(d for _, d in source)).clamp(0, 1)
    reliability = .25 + .75 * reliability
    reliability[fallback] = .25
    pseudo_center = F.normalize(pseudo)
    alignment = (pseudo_center * stat).sum(1)
    merged = statistical & (pw >= cfg["min_pool_weight"]) & (alignment >= cfg["pool_cosine"])
    if cfg["pool_mix"] == 0:
        merged.fill_(False)
    center = stat.clone()
    center[fallback] = F.normalize(fallback_sum[fallback])
    w = cfg["pool_mix"]
    center[merged] = F.normalize((1-w)*stat[merged] + w*pseudo_center[merged])

    if paper_audit is not None:
        paper_audit.prototypes(hospitals, z_all, stat, center, statistical, merged)
    means, hist = zip(*summaries)
    m = torch.stack(means)
    b = torch.stack(hist).clamp_min(1e-8)
    geo = (1 - F.normalize(m) @ F.normalize(m).T) / 2
    mid = (b[:, None] + b[None]) / 2
    js = ((b[:, None] * (b[:, None] / mid).log() +
           b[None] * (b[None] / mid).log()).sum(2) / (2*np.log(2)))
    omega = cfg["feature_weight"] * ((m.norm(dim=1)[:, None] > 1e-6) & (m.norm(dim=1)[None] > 1e-6))
    distance = omega * geo + (1 - omega) * js
    distance.fill_diagonal_(torch.inf)
    result = []
    audit = []
    candidates = []
    diagnostics = Counter()
    stage_counts = {}
    query_bias = []
    rank_scores = [[] for _ in range(k)]
    coverage = {"agreement_only" if t is None else f"{t:.2f}":
                [[0] * k, [0] * k] for t in SOFT_THRESHOLDS}
    for i, h in enumerate(hospitals):
        ids = torch.as_tensor(h.ids, device=device)
        neg = torch.as_tensor(h.negative, device=device)
        n_count = int(neg.sum())
        diagnostics.update({"N": n_count, "U": len(ids) - n_count})
        neighbors = min(cfg["neighbors"], len(hospitals) - 1)
        chosen = distance[i].argsort(stable=True)[:neighbors].tolist()
        selected = chosen or [None]
        hweight = (-distance[i, chosen] / cfg["neighbor_temperature"]).softmax(0) if chosen else torch.ones(1, device=device)
        route = hweight.expand(len(ids), -1).clone()
        allowed = available.clone()
        allowed[h.query] = False
        z, alt_z = z_all[i]
        query_ids = torch.tensor([hospitals[j].query if j is not None else -1 for j in selected],device=device)
        groups = (("n", neg, allowed), ("u", ~neg, available))
        routed_active = not (cfg.get("no_proto_routing", False) or cfg.get("global_teacher", False))
        for suffix, mask, eligible in (groups if routed_active or paper_audit is not None else ()):
            stats = [0, 0]
            route[mask] = cluster_route(z, mask.nonzero().flatten(), eligible, center, reliability, hweight,
                                        query_ids, cfg, seed + i, stats)
            diagnostics[f"valid_cluster_{suffix}"] += stats[0]
            diagnostics[f"routed_{suffix}"] += stats[1] if routed_active else 0
            diagnostics[f"base_vote_{suffix}"] += int(mask.sum()) - (stats[1] if routed_active else 0)
        teacher_views = [[], []]
        for j in (selected if not cfg.get("global_teacher", False) or paper_audit is not None else ()):
            net.load_state_dict(global_state if j is None else snapshots[j])
            for zidx, strength in enumerate((0, .10)):
                teacher_views[zidx].append(forward(ids, strength, False, seed + i * 10000))
        targets, checks, refs, routed_targets, global_targets = [], [], [], [], []
        for view_index, (arr, feat) in enumerate(zip(teacher_views, (z, alt_z))):
            if arr:
                y = torch.stack(arr)
                pred = (y * route.T[:, :, None]).sum(0)
                base_pred = (y * hweight[:, None, None]).sum(0)
            else:
                pred = base_pred = global_views[i][view_index]
            if cfg.get("global_teacher", False) or paper_audit is not None:
                global_targets.append(condition(global_views[i][view_index], neg, h.query, h.rate))
            active_pred = pred if routed_active else base_pred
            targets.append(global_targets[-1] if cfg.get("global_teacher", False)
                           else condition(active_pred, neg, h.query, h.rate))
            if paper_audit is not None:
                routed_targets.append(condition(pred, neg, h.query, h.rate))
            if cfg["trace_soft_stages"] and not checks:
                base = (y * hweight[:, None, None]).sum(0)
                prior = 1 - n_count / (h.rate * len(ids))
                mean_query = float(base[:, h.query].mean())
                query_bias.append(dict(hospital=i, query=h.query, prior=prior, mean=mean_query, bias=mean_query-prior))
                for name, probs in (
                    ("base_teacher", (y * hweight[:, None, None]).sum(0)),
                    ("cluster_route", pred),
                    ("conditioned", targets[-1]),
                ):
                    stage_bins = stage_counts.setdefault(name, [[0] * k, [0] * k])
                    for group, mask in enumerate((neg, ~neg)):
                        histogram = torch.bincount(probs[mask].argmax(1), minlength=k).tolist()
                        stage_bins[group] = [a + b for a, b in zip(stage_bins[group], histogram)]
            plain = (global_targets[-1] if cfg.get("global_teacher", False)
                     else condition(base_pred, neg, h.query, h.rate))
            ref = (feat @ stat.T).masked_fill(~statistical, -torch.inf)
            ref[neg, h.query] = -torch.inf
            refs.append(ref.max(1).indices)
            checks.append(plain)
        score, top = targets[0].max(1)
        alt_score, alt_top = targets[1].max(1)
        confidence = torch.minimum(score, alt_score)
        agree = top == alt_top
        if cfg["trace_soft_stages"]:
            for c in range(k):
                rank_scores[c].extend(confidence[agree & (top == c)].tolist())
        for t in SOFT_THRESHOLDS:
            selected_gate = agree if t is None else agree & (confidence >= t)
            bins = coverage["agreement_only" if t is None else f"{t:.2f}"]
            for index, group in enumerate((neg, ~neg)):
                values = torch.bincount(top[selected_gate & group], minlength=k).tolist()
                bins[index] = [a + b for a, b in zip(bins[index], values)]
        threshold = cfg["train_confidence"]
        gate = agree if threshold is None else agree & (confidence >= threshold)
        diagnostics["accepted_n"] += int((gate & neg).sum())
        diagnostics["accepted_u"] += int((gate & ~neg).sum())
        if threshold is not None:
            diagnostics["below_confidence"] += int((confidence < threshold).sum())
        diagnostics["view_disagreement"] += int((top != alt_top).sum())
        if paper_audit is not None:
            base_audit = checks if not cfg.get("global_teacher", False) else [
                condition((torch.stack(arr) * hweight[:, None, None]).sum(0), neg, h.query, h.rate)
                for arr in teacher_views]
            paper_audit.predictions(i, h, targets, gate, global_targets, base_audit, routed_targets, threshold)
        result.append((targets[0], gate, confidence if threshold is None else None))
        q1, a1 = checks[0].max(1)
        q2, a2 = checks[1].max(1)
        if cfg.get("weak_supplement"):
            plain_gate = (a1 == a2) & (torch.minimum(q1, q2) >= threshold)
            routed = ~torch.isclose(route, hweight).all(dim=1)
            flip = (a1 != top) & routed
            for suffix, mask in (("n", neg), ("u", ~neg)):
                for metric, event in (("flip", flip), ("flip_student", flip & gate),
                                      ("gate_gain", routed & gate & ~plain_gate),
                                      ("gate_loss", routed & ~gate & plain_gate)):
                    diagnostics[f"{metric}_{suffix}"] += int((mask & event).sum())
                changed = mask & flip
                transitions = torch.bincount(a1[changed]*k + top[changed], minlength=k*k)
                key = f"flip_matrix_{suffix}"
                diagnostics[key] = (transitions.cpu().numpy() + np.asarray(diagnostics[key])).tolist()
            candidates.append((agree & ~gate & (confidence >= cfg["weak_floor"]), top, confidence, flip, neg))
            result[-1] = (targets[0], gate, torch.ones_like(confidence))
        reliable_count = statistical.sum() - (neg & statistical[h.query]).int()
        support = (reliable_count >= 2) & statistical[a1] & (a1 == a2)
        support &= (refs[0] == a1) & (refs[1] == a1)
        audit.append((a1.cpu().tolist(), torch.minimum(q1, q2).cpu().tolist(),
                      support.cpu().tolist(), statistical.cpu().tolist()))
    if candidates:
        current = list(map(sum, zip(*coverage[f"{threshold:.2f}"])))
        weak_class_supplement(result, candidates, current, diagnostics, cfg)
    if cfg["trace_soft_stages"]:
        stage_counts["student_gate"] = coverage[f"{threshold:.2f}"]
        diagnostics["soft_stage_counts_n_u"] = stage_counts
        diagnostics["query_prior_bias"] = query_bias
        ranked_counts, gained, lost = [], [], []
        for scores in rank_scores:
            selected = sorted(scores, reverse=True)[:(len(scores) + 4) // 5]
            selected = [score for score in selected if score >= 2 / k]
            intersection = sum(score >= threshold for score in selected)
            ranked_counts.append(len(selected))
            gained.append(len(selected) - intersection)
            lost.append(sum(score >= threshold for score in scores) - intersection)
        diagnostics["rank20_candidates"] = dict(counts=ranked_counts, gained=gained, lost=lost)
    if cfg["soft_class_beta"]:
        class_counts = torch.zeros(k, device=device)
        for targets, accepted, _ in result:
            class_counts += torch.bincount(targets[accepted].argmax(1), minlength=k)
        weights = class_counts.clamp_min(1).pow(-cfg["soft_class_beta"])
        weights = weights * class_counts.sum().clamp_min(1) / (class_counts * weights).sum().clamp_min(1)
        result = [(targets, accepted, weights[targets.argmax(1)])
                  for targets, accepted, _ in result]
        diagnostics["soft_class_counts"] = class_counts.int().tolist()
        diagnostics["soft_class_weights"] = weights.tolist()
    return result, audit, {**diagnostics, "prototype_available": available.cpu().tolist(),
                          "prototype_statistical": statistical.cpu().tolist(), "prototype_fallback": fallback.cpu().tolist(),
                          "prototype_route_weight": reliability.cpu().tolist(), "soft_coverage_n_u": coverage,
                          "prototype_fused": merged.cpu().tolist(), "pool_weights": pw.cpu().tolist(),
                          "estimated_support": counts.sum(1).cpu().tolist(), "half_cosine": agreement.cpu().tolist(), "source_cosine": alignment.cpu().tolist()}


def update_pools(hospitals, pools, audit, cfg):
    counts = Counter()
    removed = set()
    for client, (h, pool, (labels, scores, support, available)) in enumerate(zip(hospitals, pools, audit)):
        for i, (label, score, verified) in enumerate(zip(labels, scores, support)):
            old = pool.get(i)
            if verified:
                for threshold in (.75, .78, .80, .85, .88, .90, .95):
                    if score >= threshold:
                        counts[f"verified_at_{threshold:.2f}"] += 1
            if h.negative[i] and old and old.label == h.query:
                del pool[i]
                removed.add((client, i))
                counts["removed"] += 1
                continue
            if verified and score >= cfg["observe_confidence"] and (old is None or label == old.label):
                if old is None:
                    counts["new_entries"] += 1
                high = score >= cfg["high_confidence"]
                streak = (old.successes if old else 0) + 1 if high else 0
                active = high and (old is None or old.state == "high" or streak >= cfg["recover_cycles"])
                state = "high" if active else "observe"
                pool[i] = Record(label, score * (1 if active else cfg["observe_weight"]), state, streak)
                counts[state] += 1
            elif old:
                failed = available[old.label] and verified and (label != old.label or score < (2 / len(available) if old.supplemental else cfg["observe_confidence"]))
                failures = old.failures + 1 if failed else 0
                if failures >= cfg["remove_failures"]:
                    del pool[i]
                    removed.add((client, i))
                    counts["removed"] += 1
                else:
                    pool[i] = Record(old.label, 0, "paused", failures=failures, supplemental=old.supplemental)
                    counts["paused"] += 1
            elif verified:
                counts["below_pool_probability"] += 1
            else:
                counts["pool_evidence_failed"] += 1
    k = len(audit[0][3])
    weights = [0.] * k
    eligible = [[] for _ in range(k)]
    for client, (pool, (labels, scores, support, available)) in enumerate(zip(pools, audit)):
        for record in pool.values():
            weights[record.label] += record.weight
        for i, (label, score, verified) in enumerate(zip(labels, scores, support)):
            if (client, i) not in removed and verified and available[label] and 2 / k <= score < cfg["observe_confidence"]:
                old = pool.get(i)
                if old is None or (old.label == label and old.weight == 0):
                    eligible[label].append((score, client, i))
    caps = cfg["pool_extra_cap"]
    additions = [0] * k
    for label, candidates in enumerate(eligible):
        if weights[label] >= cfg["min_pool_weight"]:
            continue
        for score, client, i in sorted(candidates, key=lambda item: (-item[0], item[1], item[2]))[:caps]:
            counts["new_entries"] += int(i not in pools[client])
            weight = score * cfg["observe_weight"]
            pools[client][i] = Record(label, weight, "observe", 0, supplemental=True)
            additions[label] += 1
            weights[label] += weight
            if weights[label] >= cfg["min_pool_weight"]:
                break
    return {**counts, "pool_fallback_by_class": additions,
            "below_gate_by_class": list(map(len, eligible)),
            "effective_weight_after_update": weights,
            "fallback_eligible_classes": [c for c in range(k)
                                          if weights[c] < cfg["min_pool_weight"] and eligible[c]]}
