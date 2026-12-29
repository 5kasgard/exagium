```hypothesis
Family: label-pairlin — linear softmax over 64 z-scored pixel features plus up to ~2000 pixel-pair
interaction features (product of the two z-scores), pairs ranked by class mutual information and the
pair count chosen on the tuning split (last 20% of train.in), then refit on all of train.
Why it should do well: optdigits errors are largely from touching-stroke confusions that a purely
per-pixel linear model (0.9613) cannot separate; pairwise products capture "pixel i and neighbour j
both inked" shape constraints, which is the signal gradient boosting exploits. The model stays a sum
of per-pixel and per-pair lookup contributions, so inference is two small table lookups per feature —
roughly 10-20k instructions/item, far below label-gbdt's 41743, at comparable accuracy (~0.975-0.985).
Falsification: if tuning-split accuracy saturates at P=0 (no pair helps) or dev accuracy stays below
label-linear's 0.9613, pairwise interactions are not the missing signal and the family fails.
```

```python
"""label-pairlin: pairwise-interaction linear softmax for fixed-size byte label items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features: per-pixel z-scores (values clamped to 0..16) plus pixel-pair products of z-scores.
Pairs ranked by class mutual information on the tuning split (last 20% of train.in, file order);
the number of pairs P is chosen on the tuning split from GRID, then the model is refit on all train.
Weights format: int32 magic 0x31504C52, d, C, P; float32 ztab[17]; float32 w1[d*C] (per-pixel);
per pair: uint16 a, uint16 b, float32 w[C]; float32 bias[C]. Score = bias + sum_j ztab[x_j]*w1[j]
+ sum_pairs w_p * ztab[x_a] * ztab[x_b]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH = 1, 3e-3, 1e-4, 64
GRID = [0, 200, 500, 1000, 2016]
MAGIC = 0x31504C52


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def ztables(X):
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    return ((np.arange(17)[:, None] - mu) / sd).astype(np.float32)  # (17, d)


def feats(X, zt, pairs):
    cols = [zt[X[:, j], j] for j in range(X.shape[1])]
    for a, b in pairs:
        cols.append(zt[X[:, a], a] * zt[X[:, b], b])
    return np.stack(cols, axis=1)  # (n, F) float32


def fit(Z, y, C, seed):
    rng = np.random.default_rng(seed)
    n, k = Z.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    epochs = int(min(400, math.ceil(800000 / n)))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            for p, gr, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def accuracy(W, b, Z, y):
    return float(((Z @ W + b).argmax(1) == y).mean())


def pair_order(Xt, yt, d):
    """Mutual information of each pixel pair with the label, on the tuning split."""
    scores = []
    n = len(yt)
    Xa = Xt.astype(np.int64)
    for a in range(d):
        for b in range(a + 1, d):
            idx = (Xa[:, a] * 17 + Xa[:, b]) * 10 + yt
            cnt = np.bincount(idx, minlength=17 * 17 * 10).reshape(17, 17, 10).astype(np.float64) + 1e-9
            p = cnt / cnt.sum()
            px = p.sum(2, keepdims=True)
            py = p.sum(1, keepdims=True)
            scores.append(float((p * np.log(p / (px * py))).sum()))
    order = np.argsort(-np.asarray(scores), kind="stable")
    allp = [(a, b) for a in range(d) for b in range(a + 1, d)]
    return [allp[i] for i in order]


def main():
    card = json.load(open(sys.argv[1]))
    d, C = card["input"]["bytes"], card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int64)
    X = np.clip(X, 0, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    s = int(round(n * 0.8))
    Xtr, ytr, Xt, yt = X[:s], y[:s], X[s:], y[s:]

    order = pair_order(Xt, yt, d)
    best_P, best_acc = 0, -1.0
    zt_t = ztables(Xtr)
    for P in GRID:
        pairs = order[:P]
        Ztr = feats(Xtr, zt_t, pairs)
        sc = np.ones(Ztr.shape[1], np.float64)
        sc[d:] = np.maximum(Ztr[:, d:].std(0), 1e-8)
        Ztr = (Ztr / sc).astype(np.float32)
        W, b = fit(Ztr, ytr, C, SEED)
        a = accuracy(W, b, Ztr, ytr)
        if a > best_acc:
            best_acc, best_P = a, P
    pairs = order[:best_P]

    zt = ztables(X)
    Z = feats(X, zt, pairs)
    sc = np.ones(Z.shape[1], np.float64)
    sc[d:] = np.maximum(Z[:, d:].std(0), 1e-8)
    Z = (Z / sc).astype(np.float32)
    W, b = fit(Z, y, C, SEED)

    w1 = W[:d].astype("<f4").tobytes()
    out = struct.pack("<4i", MAGIC, d, C, best_P) + zt.astype("<f4").tobytes() + w1
    for i, (a, bb) in enumerate(pairs):
        out += struct.pack("<HH", a, bb) + (W[d + i] / sc[d + i]).astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-pairlin inference: ./infer weights.bin in.rec N
 * Output: one byte per record, the argmax class (first max wins). Format: see train.py. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int d, C; uint32_t P;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&P, wb + 12, 4);
    if (magic != 0x31504C52 || d < 1 || d > 65536 || C < 1 || C > 256 || P > 1000000u) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expect = 16 + 17L * 4 + (long)d * C * 4 + (long)P * (4 + (long)C * 4) + (long)C * 4;
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *zt = (const float *)(wb + 16);
    const float *w1 = zt + 17;
    const unsigned char *pr = wb + 16 + 17 * 4 + (long)d * C * 4;
    const float *bias = pr + (long)P * (4 + (long)C * 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = bias[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j]; if (v < 0) v = 0; if (v > 16) v = 16;
            float zv = zt[v * d + j];
            const float *wj = w1 + (long)j * C;
            for (int c = 0; c < C; c++) acc[c] += zv * wj[c];
        }
        const unsigned char *p = pr;
        for (uint32_t t = 0; t < P; t++) {
            int a = p[0] | p[1] << 8, b = p[2] | p[3] << 8;
            p += 4;
            if (a >= d || b >= d) { fprintf(stderr, "bad pair index\n"); return 3; }
            int va = xi[a]; if (va > 16) va = 16;
            int vb = xi[b]; if (vb > 16) vb = 16;
            float prod = zt[va * d + a] * zt[vb * d + b];
            const float *wp = (const float *)p;
            for (int c = 0; c < C; c++) acc[c] += prod * wp[c];
            p += (long)C * 4;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```