```hypothesis
Family: label-xtrees — an extremely randomized tree (ExtraTrees) ensemble for fixed-size byte label tasks.
Why: optdigits is 64 ordinal pixels; axis-aligned threshold ensembles handle the digit-stroke interactions
well (gbdt shows trees suit this data), but ExtraTrees randomize both feature and threshold per node and
average full class distributions over many shallow trees, which cuts variance without the sequential cost
of boosting. Inference is a pure tree walk (~depth 16 comparisons per tree), so with ~250 trees cost should
be ~5-10k instructions/item, well under label-gbdt's 41743, at near-equal accuracy. Hyperparameters
(max_leaves, mtry) are chosen on the card's tuning split (last 20% of train.in in file order), then the
final forest is trained on all of train with a fixed seed, so reproduce gets byte-identical weights.
Falsified if: dev accuracy < ~0.96 (fails to approach label-linear's neighbors), or cost per item meets or
exceeds label-gbdt without an accuracy win.
```

```python
"""label-xtrees: extremely randomized tree ensemble for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
ExtraTrees: for each tree, at each node sample mtry features, one random threshold per feature
(uniform over observed range), take the best Gini split; leaves store class frequencies.
Weights format: int32 magic 0x46535231, d, C, T; int32 tree offsets[T+1]; per-node int32
feat(-1=leaf), thr, left, right (leaf id in right); float32 leaf probabilities[leafcount][C].
Hyperparameters (max_leaves, mtry) tuned on the last 20% of train.in in file order, then final
forest trained on all of train."""
import json, struct, sys

import numpy as np

MAGIC = 0x46535231
SEED = 1
MIN_LEAF = 2
MAX_DEPTH = 16
TUNE_TREES = 80
FINAL_TREES = 250
COMBOS = [(64, 8), (128, 8), (256, 8), (64, 16), (128, 16), (256, 16)]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(X, y, C, rng, max_leaves, mtry, nodes, leaves):
    n, d = X.shape
    nleaf = [0]

    def leaf_of(idx):
        p = np.bincount(y[idx], minlength=C).astype(np.float64)
        p /= len(idx)
        lid = len(leaves)
        leaves.append(p.astype(np.float32))
        nleaf[0] += 1
        return lid

    def rec(idx, depth):
        cnt = np.bincount(y[idx], minlength=C)
        if (depth >= MAX_DEPTH or len(idx) < 2 * MIN_LEAF or cnt.max() == len(idx)
                or nleaf[0] + 2 > max_leaves):
            nodes.append([-1, 0, -1, leaf_of(idx)])
            return len(nodes) - 1
        g = 1.0 - float(((cnt / len(idx)) ** 2.0).sum())
        bestgain, bestf, bestthr, bestmask = -1.0, -1, 0, None
        for f in rng.choice(d, size=mtry, replace=False):
            v = X[idx, f]
            lo, hi = int(v.min()), int(v.max())
            if lo == hi:
                continue
            thr = int(rng.integers(lo, hi))
            mask = v <= thr
            nl = int(mask.sum())
            nr = len(idx) - nl
            if nl < MIN_LEAF or nr < MIN_LEAF:
                continue
            cl = np.bincount(y[idx[mask]], minlength=C)
            cr = cnt - cl
            gain = (g - (nl / len(idx)) * (1.0 - ((cl / nl) ** 2.0).sum())
                    - (nr / len(idx)) * (1.0 - ((cr / nr) ** 2.0).sum()))
            if gain > bestgain:
                bestgain, bestf, bestthr, bestmask = gain, int(f), thr, mask
        if bestf < 0:
            nodes.append([-1, 0, -1, leaf_of(idx)])
            return len(nodes) - 1
        nid = len(nodes)
        nodes.append([0, 0, 0, 0])
        l = rec(idx[bestmask], depth + 1)
        r = rec(idx[~bestmask], depth + 1)
        nodes[nid] = [bestf, bestthr, l, r]
        return nid

    rec(np.arange(n), 0)


def train_forest(X, y, C, rng, n_trees, max_leaves, mtry):
    nodes, leaves, offs = [], [], [0]
    for _ in range(n_trees):
        build_tree(X, y, C, rng, max_leaves, mtry, nodes, leaves)
        offs.append(len(nodes))
    return offs, nodes, leaves


def predict(X, offs, nodes, leaves, C):
    n = len(X)
    feat = np.array([nd[0] for nd in nodes], np.int64)
    thr = np.array([nd[1] for nd in nodes], np.int64)
    left = np.array([nd[2] for nd in nodes], np.int64)
    right = np.array([nd[3] for nd in nodes], np.int64)
    leafmat = np.stack(leaves) if leaves else np.zeros((0, C), np.float32)
    P = np.zeros((n, C), np.float64)
    for t in range(len(offs) - 1):
        cur = np.full(n, offs[t], np.int64)
        active = np.arange(n)
        while active.size:
            nd = cur[active]
            isl = feat[nd] < 0
            if isl.any():
                P[active[isl]] += leafmat[right[nd[isl]]]
            internal = active[~isl]
            if internal.size == 0:
                break
            ndi = cur[internal]
            goleft = X[internal, feat[ndi]] <= thr[ndi]
            cur[internal] = np.where(goleft, left[ndi], right[ndi])
            active = internal
    return P.argmax(1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(X)
    cut = n - max(1, n // 5)
    Xt, yt, Xv, yv = X[:cut], y[:cut], X[cut:], y[cut:]

    best_acc, best = -1.0, COMBOS[0]
    for ml, mr in COMBOS:
        rng = np.random.default_rng(SEED)
        offs, nodes, leaves = train_forest(Xt, yt, C, rng, TUNE_TREES, ml, mr)
        acc = float((predict(Xv, offs, nodes, leaves, C) == yv).mean())
        if acc > best_acc:
            best_acc, best = acc, (ml, mr)
    max_leaves, mtry = best

    rng = np.random.default_rng(SEED)
    offs, nodes, leaves = train_forest(X, y, C, rng, FINAL_TREES, max_leaves, mtry)
    feat = np.array([nd[0] for nd in nodes], np.int32)
    thr = np.array([nd[1] for nd in nodes], np.int32)
    left = np.array([nd[2] for nd in nodes], np.int32)
    right = np.array([nd[3] for nd in nodes], np.int32)
    leafmat = np.stack(leaves).astype("<f4") if leaves else np.zeros((0, C), "<f4")
    d = X.shape[1]
    out = struct.pack("<4i", MAGIC, d, C, len(offs) - 1)
    out += np.array(offs, np.int32).astype("<i4").tobytes()
    out += feat.astype("<i4").tobytes() + thr.astype("<i4").tobytes()
    out += left.astype("<i4").tobytes() + right.astype("<i4").tobytes()
    out += leafmat.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-xtrees: extremely randomized tree ensemble for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format (see train.py): int32 magic 0x46535231, d, C, T; int32 offsets[T+1]; per-node int32
 * feat(-1=leaf), thr, left, right (leaf id for leaves); float32 leafprobs[leafcount][C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static int32_t rd32(const unsigned char *b) {
    return (int32_t)((uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || rd32(wb) != 0x46535231) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = rd32(wb + 4), C = rd32(wb + 8), T = rd32(wb + 12);
    if (d < 1 || d > 65536 || C < 1 || C > 256 || T < 1 ||
        nw < 16 + 4L * (T + 1)) { fprintf(stderr, "bad weights header\n"); return 3; }
    const unsigned char *ob = wb + 16;
    long nnodes = rd32(ob + 4L * T);
    if (nnodes < 1) { fprintf(stderr, "bad weights size\n"); return 3; }
    size_t fixed = 16 + 4L * (T + 1) + 16L * nnodes;
    if (nw < (long)fixed) { fprintf(stderr, "bad weights size\n"); return 3; }
    long rest = nw - (long)fixed;
    if (rest % (4L * C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    long nleaf = rest / (4L * C);
    const int32_t *feat = (const int32_t *)(ob + 4L * (T + 1));
    const int32_t *thr = feat + nnodes, *left = thr + nnodes, *right = left + nnodes;
    const float *leafm = (const float *)(wb + fixed);
    for (long i = 0; i < nnodes; i++) {
        if (feat[i] < 0) {
            if (right[i] < 0 || right[i] >= nleaf) { fprintf(stderr, "bad leaf id\n"); return 3; }
        } else {
            if (feat[i] >= d || left[i] < 0 || left[i] >= nnodes ||
                right[i] < 0 || right[i] >= nnodes) { fprintf(stderr, "bad node\n"); return 3; }
        }
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = 0.0f;
        for (int32_t t = 0; t < T; t++) {
            long node = rd32(ob + 4L * t);
            for (;;) {
                int32_t f = feat[node];
                if (f < 0) {
                    const float *p = leafm + (long)right[node] * C;
                    for (int c = 0; c < C; c++) s[c] += p[c];
                    break;
                }
                node = xi[f] <= (int)thr[node] ? left[node] : right[node];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```