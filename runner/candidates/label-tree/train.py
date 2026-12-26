"""Q104: one best-first decision tree with transfer's identical split/grow/size rules.
python3 -s -P train.py card.json train.in train.key weights.bin
Fit internal last 20% tuning split (same policy as label-gbdt), then refit on all train.
Tree functions ported unchanged from transfer/families.py at dffb80ec3031d8b65ab4b863931d736a1298dd84.
No dev or test input enters training. Single-thread NumPy and deterministic ties.
"""
import heapq
import json
import struct
import sys
import numpy as np

MAX_LEAVES = 2048  # Q104's fixed maximum
TUNE = 0.2        # label cards' fixed last 20% (label-gbdt convention)


def tree_split(X, y, C, cat):
    """(gain, (column, lo, span)) of the test on one byte that lowers Gini impurity x rows the most, or None if none lowers it.
    A test asks whether lo <= byte <= lo + span: "byte <= v" on every column, "byte == v" on a categorical one."""
    n, d = X.shape
    tot = np.bincount(y, minlength=C).astype(np.float64)
    if tot.max() == n:
        return None
    V = int(X.max()) + 1
    at = (X.astype(np.int64) + np.arange(d) * V) * C + y[:, None]
    H = np.bincount(at.ravel(), minlength=d * V * C).reshape(d, V, C).astype(np.float64)   # rows with byte v in column j, by class
    best = (1e-9, None)
    for equal, cols in ((False, np.arange(d)), (True, np.flatnonzero(cat))):
        if not len(cols):
            continue
        inside = H[cols] if equal else H.cumsum(axis=1)
        a = inside.sum(axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = (inside ** 2).sum(axis=2) / a + ((tot - inside) ** 2).sum(axis=2) / (n - a) - (tot ** 2).sum() / n
        g[(a == 0) | (a == n)] = -1.0
        k = int(g.argmax())
        if g.flat[k] > best[0]:
            j, v = divmod(k, V)
            best = (float(g.flat[k]), (int(cols[j]), v, 0) if equal else (j, 0, v))
    return best if best[1] else None


def tree_inside(X, test):
    j, lo, span = test
    return (X[:, j] >= lo) & (X[:, j] <= lo + span)


def tree_grow(X, y, C, cat, leaves):
    """Best first: the leaf whose best split gains the most is split next, until there are that many leaves or no split gains.
    So a tree with fewer leaves is the first part of one with more. Returns the splits in order: (node, test, inside, outside)."""
    rows, heap, splits = {0: np.arange(len(y))}, [], []

    def look(k):
        s = tree_split(X[rows[k]], y[rows[k]], C, cat)
        if s:
            heapq.heappush(heap, (-s[0], k, s[1]))
    look(0)
    while heap and len(splits) + 1 < leaves:
        _, k, test = heapq.heappop(heap)
        r, a, b = rows.pop(k), 2 * len(splits) + 1, 2 * len(splits) + 2
        on = tree_inside(X[r], test)
        rows[a], rows[b] = r[on], r[~on]
        splits.append((k, test, a, b))
        look(a)
        look(b)
    return splits


def tree_model(splits, X, y, C):
    """Leaves get the most frequent class of their training rows; nodes keep the order of the splits, so a child comes after its parent."""
    rows, at = {0: np.arange(len(y))}, {k: i for i, (k, _, _, _) in enumerate(splits)}
    for k, test, a, b in splits:
        r = rows.pop(k)
        on = tree_inside(X[r], test)
        rows[a], rows[b] = r[on], r[~on]
    ref = lambda k: at[k] if k in at else ~int(np.bincount(y[rows[k]], minlength=C).argmax())
    return dict(root=ref(0), nodes=[(*test, ref(a), ref(b)) for _, test, a, b in splits], C=C)


def tree_predict(m, X):
    k = np.full(len(X), m["root"], dtype=np.int64)
    T = np.array(m["nodes"], dtype=np.int64).reshape(-1, 5)
    while (k >= 0).any():
        on = np.flatnonzero(k >= 0)
        t = T[k[on]]
        v = X[on, t[:, 0]]
        k[on] = np.where((v >= t[:, 1]) & (v <= t[:, 1] + t[:, 2]), t[:, 3], t[:, 4])
    return ~k


def tree_size(splits, X, y, C, V, yv):
    """The number of leaves with the most right answers on (V, yv), of all sizes these splits pass through; the smallest one on a tie."""
    top = lambda r: int(np.bincount(y[r], minlength=C).argmax())
    rows, held = {0: np.arange(len(y))}, {0: np.arange(len(yv))}
    right = {0: int((yv == top(rows[0])).sum())}
    now = right[0]
    best = (now, -1)
    for n, (k, test, a, b) in enumerate(splits, 2):
        r, h = rows.pop(k), held.pop(k)
        on, hon = tree_inside(X[r], test), tree_inside(V[h], test)
        now -= right.pop(k)
        for c, rc, hc in ((a, r[on], h[hon]), (b, r[~on], h[~hon])):
            rows[c], held[c] = rc, hc
            right[c] = int((yv[hc] == top(rc)).sum())
            now += right[c]
        best = max(best, (now, -n))
    return -best[1]


def tree_bytes(m, d):
    """int32 magic 0x54524545, d, C, nodes n, root; n x (int32 column, lo, span, child inside, child outside); a child < 0 is the leaf ~child."""
    return (struct.pack("<5i", 0x54524545, d, m["C"], len(m["nodes"]), m["root"])
            + np.array(m["nodes"], dtype="<i4").reshape(-1, 5).tobytes())


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        if len(data)-i < 4:
            raise ValueError("truncated length")
        k = struct.unpack_from("<I", data, i)[0]
        i += 4
        if k > len(data)-i:
            raise ValueError("truncated record")
        out.append(data[i:i+k])
        i += k
    return out


def fit(card, X, y):
    d, C = card["input"]["bytes"], card["classes"]
    if not 1 <= d <= 65535 or not 1 <= C <= 255:
        raise ValueError("unsupported shape or classes")
    if X.ndim != 2 or X.shape[1] != d or len(X) != len(y) or not len(y):
        raise ValueError("bad training array shape")
    if np.any(y < 0) or np.any(y >= C):
        raise ValueError("label out of range")
    types = card["input"]["types"]
    if len(types) != d or any(t not in ("ordinal", "categorical") for t in types):
        raise ValueError("invalid input types")
    cat = np.array([t == "categorical" for t in types])
    cut = len(X) - int(len(X) * TUNE)
    # A tiny training set with no tuning rows cannot justify splitting.
    leaves = 1
    if cut < len(X):
        splits = tree_grow(X[:cut], y[:cut], C, cat, MAX_LEAVES)
        leaves = tree_size(splits, X[:cut], y[:cut], C, X[cut:], y[cut:])
    full = tree_grow(X, y, C, cat, leaves)
    return tree_model(full, X, y, C), leaves


def main():
    if len(sys.argv) != 5:
        raise SystemExit("usage: train.py card.json train.in train.key weights.bin")
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    xs, ys = records(sys.argv[2]), records(sys.argv[3])
    if len(xs) != len(ys) or not xs or any(len(r) != d for r in xs) or any(len(r) != 1 for r in ys):
        raise ValueError("bad training records")
    X = np.frombuffer(b"".join(xs), dtype=np.uint8).reshape(-1, d)
    y = np.frombuffer(b"".join(ys), dtype=np.uint8).astype(np.int64)
    model, leaves = fit(card, X, y)
    print(f"selected {leaves} leaves; fitted {len(model['nodes']) + 1}", file=sys.stderr)
    open(sys.argv[4], "wb").write(tree_bytes(model, d))


if __name__ == "__main__":
    main()
