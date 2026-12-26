```hypothesis
Family: label-rf — a bagged random forest (CART trees on bootstrap samples, 8-of-64 random features per split, integer thresholds 0..16) for fixed-size byte label tasks. Unlike boosting (label-gbdt), trees are independent, so inference is a fixed short traversal per tree plus vote, which should land near GBDT accuracy on optdigits (trees on pixel counts are strong here; dev oracle shows complementary errors, and variance reduction via bagging fits this small noisy data) at fewer instructions per item. Risk: if dev accuracy is >0.01 below label-gbdt or cost exceeds ~42k Ir/item, the family does not pay off and should be dropped.
```
```python
"""label-rf: bagged random forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, single thread, numpy only)
Weights: int32 magic 0x52464631, T, d; int32 roots[T]; then nodes, each 16 bytes:
  int32 feature (-1 = leaf), int32 left child index (leaf: -1, right child = left+1),
  int32 threshold (go left if byte <= thr), int32 leaf class."""
import json, struct, sys
import numpy as np

NTREES, DEPTH, NFEATS, MINN, SEED, CMAX = 64, 12, 8, 2, 1, 17


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i + 4 <= len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def best_split(x, y0, feats, C):
    n = y0.size
    tot = np.bincount(y0, minlength=C).astype(np.float64)
    gini_p = 1.0 - ((tot / n) ** 2).sum()
    best_gain, best_f, best_t = 1e-12, -1, 0
    for f in feats:
        cnt = np.bincount(y0 * CMAX + x[:, f], minlength=C * CMAX).reshape(C, CMAX).astype(np.float64)
        cum = np.cumsum(cnt, axis=1)[:, :CMAX - 1]          # left class counts for thr t = 0..15
        nl = cum.sum(axis=0)
        nr = n - nl
        ok = (nl > 0) & (nr > 0)
        if not ok.any():
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            gl = 1.0 - ((cum / nl) ** 2).sum(axis=0)
            gr = 1.0 - (((cnt.sum(1)[:, None] - cum) / nr) ** 2).sum(axis=0)
        gain = gini_p - (nl / n * gl + nr / n * gr)
        gain[~ok] = -1.0
        t = int(np.argmax(gain))
        if gain[t] > best_gain:
            best_gain, best_f, best_t = float(gain[t]), int(f), t
    return best_f, best_t


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    roots, nodes = [], []

    def grow(idx, depth):
        y0 = y[idx]
        bc = np.bincount(y0, minlength=C)
        if depth >= DEPTH or idx.size < MINN or (bc > 0).sum() == 1:
            nodes.append([-1, -1, 0, int(bc.argmax())])
            return
        feats = rng.choice(d, NFEATS, replace=False)
        f, t = best_split(X[idx], y0, feats, C)
        if f < 0:
            nodes.append([-1, -1, 0, int(bc.argmax())])
            return
        me = len(nodes)
        nodes.append([f, 0, t, 0])  # left fixed up below
        mask = X[idx, f] <= t
        li = grow(idx[mask], depth + 1)
        nodes[me][1] = li
        grow(idx[~mask], depth + 1)

    for _ in range(NTREES):
        boot = rng.integers(0, n, n)
        roots.append(len(nodes))
        grow(boot, 0)

    out = struct.pack("<3i", 0x52464631, NTREES, d)
    out += struct.pack("<%di" % NTREES, *roots)
    for nd in nodes:
        out += struct.pack("<4i", nd[0], nd[1], nd[2], nd[3])
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rf: random forest inference. ./infer weights.bin in.rec N
 * Output: one byte per record, the class with most votes (first max wins). Format: see train.py. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights\n"); return 3; }
    int T = hd[1], d = hd[2];
    if (T < 1 || T > 4096 || d < 1 || d > 65535) { fprintf(stderr, "bad header\n"); return 3; }
    long body = nw / 4 - 3;                       /* int32 words after header */
    if (body < T + 4 || (body - T) % 4 != 0) { fprintf(stderr, "bad weights size\n"); return 3; }
    long nnodes = (body - T) / 4;
    const int32_t *roots = hd + 3, *nd = hd + 3 + T;
    for (long i = 0; i < nnodes; i++) {
        int32_t f = nd[i * 4 + 0], l = nd[i * 4 + 1];
        if (f < -1 || f >= d) { fprintf(stderr, "bad node feature\n"); return 3; }
        if (f >= 0 && (l < 0 || l + 1 >= nnodes)) { fprintf(stderr, "bad node child\n"); return 3; }
    }
    for (int t = 0; t < T; t++)
        if (roots[t] < 0 || roots[t] >= nnodes) { fprintf(stderr, "bad root\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int *votes = malloc(sizeof(int) * 256);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(votes, 0, sizeof(int) * 256);
        for (int t = 0; t < T; t++) {
            long j = roots[t];
            while (nd[j * 4 + 0] >= 0)
                j = ((int)xi[nd[j * 4 + 0]] <= nd[j * 4 + 2]) ? nd[j * 4 + 1] : nd[j * 4 + 1] + 1;
            votes[nd[j * 4 + 3]]++;
        }
        unsigned char best = 0;
        for (int c = 1; c < 256; c++) if (votes[c] > votes[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    return 0;
}
```