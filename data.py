"""Simulated hospitals and their one-sided review masks."""
from dataclasses import dataclass
from pathlib import Path
import pickle
import struct

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix


DATASETS = ("cifar10", "fashion-mnist", "octmnist", "dermamnist", "pathmnist")
DATA_OVERRIDES = {
    "octmnist": {},
    "dermamnist": dict(clients=14, train_per_client=200, test_per_client=50),
    "pathmnist": dict(clients=50, train_per_client=1600, query_fraction=.20, review_fraction=.20),
    "cifar10": dict(train_per_client=900, test_per_client=150),
    "fashion-mnist": dict(train_per_client=1000, test_per_client=150),
}


@dataclass
class Hospital:
    query: int
    ids: np.ndarray
    negative: np.ndarray
    rate: float
    reviewed: np.ndarray | None = None


def read_data(root: Path, dataset: str, split_policy="official"):
    if dataset in {"octmnist", "dermamnist", "pathmnist"}:
        with np.load(root / "medmnist" / f"{dataset}.npz", allow_pickle=False) as z:
            x, y, xt, yt = (z[f"{part}_{key}"] for part in ("train", "test") for key in ("images", "labels"))
            if split_policy == "official":
                return x, y, xt, yt
            xv, yv = z["val_images"], z["val_labels"]
        if dataset == "octmnist":
            return x, y, np.concatenate((xt, xv)), np.concatenate((yt, yv))
        if dataset == "pathmnist":
            return np.concatenate((x, xv)), np.concatenate((y, yv)), xt, yt
        rng = np.random.default_rng(20261130)
        to_test = np.zeros(len(yv), dtype=bool)
        for label in np.unique(yv):
            ids = np.flatnonzero(yv.ravel() == label)
            to_test[rng.permutation(ids)[:round(len(ids) * .20)]] = True
        return (np.concatenate((x, xv[~to_test])), np.concatenate((y, yv[~to_test])),
                np.concatenate((xt, xv[to_test])), np.concatenate((yt, yv[to_test])))
    if dataset == "fashion-mnist":
        def idx(name):
            with (root / dataset / name).open("rb") as f:
                _, ndim = struct.unpack(">BB", f.read(4)[2:])
                shape = struct.unpack(f">{ndim}I", f.read(4 * ndim))
                return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)
        return tuple(idx(f"{part}-{key}-idx{dim}-ubyte")
                     for part in ("train", "t10k") for key, dim in (("images", 3), ("labels", 1)))
    if dataset == "cifar10":
        folder = root / dataset / "cifar-10-batches-py"
        def read(names):
            batches = []
            for name in names:
                with (folder / name).open("rb") as f:
                    batches.append(pickle.load(f, encoding="bytes"))
            x = np.concatenate([b[b"data"] for b in batches])
            y = np.concatenate([b[b"labels"] for b in batches])
            return x.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), y
        return (*read([f"data_batch_{i}" for i in range(1, 6)]), *read(["test_batch"]))
    raise ValueError(dataset)


def distribute(labels, queries, n, fraction, preferences, rng):
    """Capacity-constrained transport with exact per-client query counts."""
    k = preferences.shape[1]
    queues = [rng.permutation(np.flatnonzero(labels == j)) for j in range(k)]
    q = round(n * fraction)
    if q < 1 or q >= n:
        raise ValueError("Need both query and non-query quotas")
    capacity = np.array([len(x) for x in queues]) - q * np.bincount(queries, minlength=k)
    if np.min(capacity) < 0:
        raise ValueError(f"Query quotas exceed inventory: {capacity.tolist()}")
    rows = len(queries)
    edges = [(i, j, slack) for i, a in enumerate(queries) for j in range(k)
             if j != a for slack in (False, True)]
    mat = lil_matrix((rows + k, len(edges)))
    bounds, costs = [], []
    for index, (i, j, slack) in enumerate(edges):
        mat[i, index] = mat[rows + j, index] = 1
        preferred = preferences[i, j] * (n - q)
        bounds.append((0, n - q if slack else int(round(preferred))))
        costs.append((1 if slack else 0) + 1e-4 * rng.random())
    mat = mat.tocsr()
    out = linprog(costs, A_eq=mat[:rows], b_eq=np.full(rows, n - q), A_ub=mat[rows:],
                  b_ub=capacity, bounds=bounds, method="highs")
    if not out.success:
        raise ValueError(f"Non-query quotas infeasible: {out.message}")
    counts = np.zeros((rows, k), int)
    counts[np.arange(rows), queries] = q
    for (i, j, _), value in zip(edges, out.x):
        counts[i, j] += round(value)
    assert np.all(counts.sum(1) == n) and np.all(counts.sum(0) <= [len(x) for x in queues])
    pointers = np.zeros(k, int)
    clients = []
    for row in counts:
        ix = [queues[j][pointers[j]:pointers[j] + num] for j, num in enumerate(row)]
        pointers += row
        clients.append(rng.permutation(np.concatenate(ix)))
    assert len(np.unique(np.concatenate(clients))) == rows * n
    return clients, counts


def make_split(y, ytest, cfg, seed, alpha, *, retain_review=False):
    k = int(y.max()) + 1
    queries = np.arange(cfg["clients"]) % k
    if len(queries) < k:
        raise ValueError("Need one query client per class")
    preferences = np.zeros((len(queries), k))
    rng = np.random.default_rng(seed)
    for i, a in enumerate(queries):
        preferences[i, np.arange(k) != a] = rng.dirichlet(np.full(k - 1, alpha))
    train, counts = distribute(y, queries, cfg["train_per_client"], cfg["query_fraction"],
                               preferences, np.random.default_rng(seed + 41))
    test, _ = distribute(ytest, queries, cfg["test_per_client"], cfg["query_fraction"],
                         preferences, np.random.default_rng(seed + 74))
    if cfg.get("split_policy") == "final50":
        # Preserve the exact query quota in the initial client allocations. Then
        # assign each remaining test example once using the same class preferences.
        remaining = np.ones(len(ytest), dtype=bool)
        remaining[np.concatenate(test)] = False
        rng = np.random.default_rng(seed + 75)
        weights = preferences * (1 - cfg["query_fraction"])
        weights[np.arange(len(queries)), queries] = cfg["query_fraction"]
        extras = [[] for _ in queries]
        for label in range(k):
            ids = np.flatnonzero(remaining & (ytest == label))
            column = weights[:, label]
            assignments = rng.choice(len(queries), size=len(ids), p=column / column.sum())
            for i in range(len(queries)):
                extras[i].append(ids[assignments == i])
        test = [np.concatenate((ids, *extra)) for ids, extra in zip(test, extras)]
        assert np.array_equal(np.sort(np.concatenate(test)), np.arange(len(ytest)))
    review = np.random.default_rng(seed + 101)
    hospitals = []
    for i, (a, ids) in enumerate(zip(queries, train)):
        n = len(ids)
        r = max(1, round(n * cfg["review_fraction"]))
        if cfg.get("nested_review", False):
            anchor = review.choice(n, max(1, round(n * .20)), replace=False)
            prefix_rng = np.random.default_rng(np.random.SeedSequence([seed, 102, i]))
            remainder = np.setdiff1d(np.arange(n), anchor)
            ordering = np.concatenate((prefix_rng.permutation(anchor), prefix_rng.permutation(remainder)))
            selected = ordering[:r]
        else:
            selected = review.choice(n, r, replace=False)
        negative = np.zeros(n, bool)
        negative[selected] = y[ids[selected]] != a
        hospitals.append(Hospital(int(a), ids, negative, r / n, selected if retain_review else None))
    return hospitals, test, counts
