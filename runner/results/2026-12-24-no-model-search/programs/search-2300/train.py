"""Found by a search that calls no language model (MAP-Elites over byte-sequence features and boosted oblivious trees).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib + numpy)
Features: (sequence, lag k, reduction, 16-byte blocks). Trees: logistic boosting, one split per level. infer.c computes the same features."""
import struct, sys

import numpy as np

FEATS = [('x', 0, 'max', (0, 1, 2, 3)),
         ('x', 0, 'sum', (0, 1, 2, 3)),
         ('x', 0, 'sum', (3,)),
         ('D', 3, 'max', (0, 1, 2, 3)),
         ('D', 3, 'sum', (0,)),
         ('D', 4, 'max', (1,)),
         ('D', 4, 'sum', (3,)),
         ('D', 10, 'max', (2, 3)),
         ('D', 10, 'sum', (0,)),
         ('D', 11, 'max', (2, 3)),
         ('D', 14, 'max', (3,)),
         ('D', 16, 'sum', (0,)),
         ('D', 16, 'sum', (1,)),
         ('D', 18, 'max', (0, 1, 2)),
         ('D', 20, 'max', (1, 2)),
         ('D', 22, 'max', (0, 1)),
         ('D', 22, 'max', (1, 2)),
         ('D', 22, 'max', (2,)),
         ('D', 22, 'sum', (0, 1, 2)),
         ('D', 24, 'max', (0, 1, 2)),
         ('C', 1, 'max', (0, 1, 2, 3)),
         ('C', 2, 'sum', (3,)),
         ('C', 5, 'max', (1,)),
         ('C', 5, 'sum', (2, 3)),
         ('C', 12, 'max', (2,)),
         ('M', 2, 'sum', (0,)),
         ('M', 6, 'max', (2,)),
         ('M', 6, 'max', (3,)),
         ('M', 6, 'sum', (1,)),
         ('M', 6, 'sum', (3,)),
         ('M', 8, 'sum', (0,)),
         ('U', 4, 'sum', (0, 1, 2, 3)),
         ('W', 4, 'max', (0,))]
D, T, LR, LAM, NB = 3, 64, 0.5, 1.0, 64
SLOT = [0, 24, 25, 1, 26, 2, 27, 3, 28, 4, 5, 29, 30, 6, 7, 8, 9, 10, 31, 11, 12, 32, 13, 33, 14, 34, 15, 16, 35, 36, 37, 38, 17]   # where infer.c keeps each feature


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k]); i += 4 + k
    return out


def feature(X, ty, k, red, bl):
    a = X.astype(np.int16)
    s = {"x": lambda: a, "D": lambda: np.abs(a[:, k:] - a[:, :-k]), "C": lambda: np.abs(((a[:, :-2 * k] + a[:, 2 * k:] + 1) >> 1) - a[:, k:-k]),
         "M": lambda: (lambda d: np.minimum(d[:, :-k], d[:, k:]))(np.abs(a[:, k:] - a[:, :-k])),
         "U": lambda: np.maximum(a[:, k:] - a[:, :-k], 0), "W": lambda: np.maximum(a[:, :-k] - a[:, k:], 0)}[ty]()
    n = s.shape[1]; o = list(range(0, n - 15, 16)) + ([n - 16] if n % 16 else [])
    v = s[:, np.concatenate([np.arange(o[b], o[b] + 16) for b in bl])]
    return (v.max(1) if red == "max" else v.min(1) if red == "min" else v.sum(1)).astype(np.int32)


def main():
    X = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, 64)
    y = np.frombuffer(b"".join(records(sys.argv[3])), np.uint8).astype(np.float64)
    F = [feature(X, *f) for f in FEATS]
    edges = [np.unique(np.quantile(v, np.linspace(0, 1, 65)[1:-1], method="lower")) for v in F]
    B = [np.searchsorted(e, v, side="left") for e, v in zip(edges, F)]
    s = np.full(len(y), np.log(y.sum() / (len(y) - y.sum()))); bias = s[0]
    fi, th, lf = [], [], []
    for _ in range(T):
        p = 1 / (1 + np.exp(-s)); g, h, L = p - y, p * (1 - p), np.zeros(len(y), np.int64)
        for d in range(D):
            best = (-1.0, 0, 0)
            for j, b in enumerate(B):
                nl = 1 << d; i = L * NB + b
                G = np.bincount(i, g, nl * NB).reshape(nl, NB); H = np.bincount(i, h, nl * NB).reshape(nl, NB)
                lg, lh = np.cumsum(G, 1)[:, :-1], np.cumsum(H, 1)[:, :-1]; rg, rh = G.sum(1)[:, None] - lg, H.sum(1)[:, None] - lh
                q = (lg * lg / (lh + LAM) + rg * rg / (rh + LAM)).sum(0); c = int(q.argmax())
                if q[c] > best[0] + 1e-9: best = (q[c], j, c)
            _, j, c = best; L |= (B[j] > c).astype(np.int64) << d
            fi.append(j); th.append(int(edges[j][c]) if c < len(edges[j]) else 65535)
        w = -LR * np.bincount(L, g, 1 << D) / (np.bincount(L, h, 1 << D) + LAM)
        lf += [int(round(x * 2048)) for x in w]; s = s + w[L]
    open(sys.argv[4], "wb").write(struct.pack("<4i", 0x31454D4E, D, T, int(round(bias * 2048))) + struct.pack(f"<{len(fi)}B", *[SLOT[j] for j in fi]) + bytes(-len(fi) % 4)
                                  + struct.pack(f"<{len(th)}H", *th) + struct.pack(f"<{len(lf)}h", *lf))


if __name__ == "__main__":
    main()
