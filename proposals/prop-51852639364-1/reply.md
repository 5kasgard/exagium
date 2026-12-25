```hypothesis
Family: label-ebm2 — a binned additive logistic model (GA2M/EBM style) with learned per-byte main-effect tables plus
full 256x256 pairwise interaction tables for a few pairs selected by interaction information on the tuning split.
Why it should do well: the card pre-bins ordinals into 255 quantile bins, so a free per-bin weight captures the
non-linear shape functions that label-linear's z-scored single weight per column misses; top pairwise tables
(e.g. education x occupation, hours x age) capture most of the signal edge GBDT has over linear. Inference is one
table add per column plus one per pair (~20-80 adds), so cost/item should be far below label-linear's 719 Ir.
Tuning (P in {16,32}, L2 in {1e-4,3e-4}) is done on the last 20% of train.in only, then retrained on all of train;
training is convex, full-batch Adam, seed-free and byte-reproducible.
What failure looks like: dev accuracy at or below label-linear (0.8524), meaning pairwise tables add no signal over
main effects, or accuracy gains that vanish under the L2 needed to keep the sparse pair tables from overfitting.
```

```python
"""label-ebm2: binned additive logistic (main effects + selected pairwise interaction tables).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed-free, single thread)
Each byte column j gets a free table M[j][0..255]; a few column pairs get full tables I[k][256][256].
Score = b + sum_j M[j, x_j] + sum_k I[k, x_a, x_b]; class = score > 0.
Pairs chosen by interaction information (MI(joint,y) - MI(a,y) - MI(b,y)) on the tuning split (last 20% of
train.in in file order); hyperparameters (P, L2) chosen there too, then the model is refit on all of train.
Weights: int32 magic 0x45424D32, d, P, C(=2); int32 pairs[2P]; f32 M[d*256]; f32 b; f32 I[P*256*256]."""
import json, struct, sys

import numpy as np

MAGIC = 0x45424D32
EPOCHS, LR = 500, 0.05
CONFIGS = [(16, 1e-4), (32, 1e-4), (16, 3e-4), (32, 3e-4)]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def mi(x, y, K):
    """Mutual information in bits between byte column x (values < K) and binary y."""
    c = np.bincount(x.astype(np.int64) * 2 + y, minlength=2 * K).reshape(K, 2).astype(np.float64)
    n = c.sum()
    if n == 0:
        return 0.0
    px = c.sum(1, keepdims=True) / n
    py = c.sum(0, keepdims=True) / n
    p = c / n
    m = p > 0
    return float((p[m] * np.log2(p[m] / (px * py)[m])).sum())


def fit(X, y, pairs, lam, epochs=EPOCHS, lr=LR):
    n, d = X.shape
    M = np.zeros((d, 256))
    I = np.zeros((len(pairs), 256, 256))
    b = 0.0
    mM, vM = np.zeros_like(M), np.zeros_like(M)
    mI, vI = np.zeros_like(I), np.zeros_like(I)
    mb = vb = 0.0
    cols = [X[:, j].astype(np.int64) for j in range(d)]
    pj = [X[:, a].astype(np.int64) * 256 + X[:, c] for a, c in pairs]
    for t in range(1, epochs + 1):
        s = np.full(n, b)
        for j in range(d):
            s += M[j, cols[j]]
        for k in range(len(pairs)):
            s += I[k, cols[pairs[k][0]], cols[pairs[k][1]]]
        np.clip(s, -30.0, 30.0, out=s)
        g = (1.0 / (1.0 + np.exp(-s)) - y) / n
        gb = g.sum()
        gM = np.empty_like(M)
        for j in range(d):
            gM[j] = np.bincount(cols[j], weights=g, minlength=256) + lam * M[j]
        gI = np.empty_like(I)
        for k in range(len(pairs)):
            gI[k] = np.bincount(pj[k], weights=g, minlength=65536).reshape(256, 256) + lam * I[k]
        for p_, g_, m_, v_ in ((M, gM, mM, vM), (I, gI, mI, vI)):
            m_ *= 0.9; m_ += 0.1 * g_
            v_ *= 0.999; v_ += 0.001 * g_ * g_
            p_ -= lr * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return M, I, b


def scores(X, M, I, pairs, b):
    s = np.full(X.shape[0], b)
    for j in range(X.shape[1]):
        s += M[j, X[:, j]]
    for k, (a, c) in enumerate(pairs):
        s += I[k, X[:, a], X[:, c]]
    return s


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    n_tr = n - n // 5  # tuning = last 20% in file order
    Xtr, ytr, Xtu, ytu = X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:]

    # pair selection on the tuning split only
    col_mi = [mi(Xtu[:, j], ytu, 256) for j in range(d)]
    ranked = []
    for i in range(d):
        for j in range(i + 1, d):
            inter = mi(Xtu[:, i] * 256 + Xtu[:, j], ytu, 65536) - col_mi[i] - col_mi[j]
            ranked.append((inter, i, j))
    ranked.sort(key=lambda z: (-z[0], z[1], z[2]))

    best = None
    for P, lam in CONFIGS:
        pairs = [(i, j) for _, i, j in ranked[:P]]
        M, I, b = fit(Xtr, ytr, pairs, lam)
        acc = float(((scores(Xtu, M, I, pairs, b) > 0.0) == (ytu == 1)).mean())
        if best is None or acc > best[0]:
            best = (acc, pairs, lam)
    pairs, lam = best[1], best[2]

    M, I, b = fit(X, y, pairs, lam)
    out = struct.pack("<4i", MAGIC, d, len(pairs), 2)
    for a, c in pairs:
        out += struct.pack("<2i", a, c)
    out += M.astype("<f4").tobytes() + struct.pack("<f", b) + I.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ebm2 inference: ./infer weights.bin in.rec N
 * Score = b + sum_j M[j*256+x_j] + sum_k I[k*65536 + x_a*256 + x_b]; output byte = score > 0.
 * Weights: int32 magic 0x45424D32, d, P, C(=2); int32 pairs[2P]; f32 M[d*256]; f32 b; f32 I[P*256*256]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x45424D32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d < 1 || d > 4096 || C != 2 || P < 0 || P > 4096 ||
        nw != 16 + 8L * P + 4L * ((long)d * 256 + 1 + (long)P * 65536)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const int32_t *pr = hd + 4;
    const float *M = (const float *)(pr + 2L * P), *b = M + (long)d * 256, *I = b + 1;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float s = b[0];
        for (int j = 0; j < d; j++) s += M[(long)j * 256 + xi[j]];
        for (int t = 0; t < P; t++) {
            int a = pr[2 * t], c = pr[2 * t + 1];
            s += I[((long)t << 16) + ((long)xi[a] << 8) + xi[c]];
        }
        unsigned char out = s > 0.0f ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```