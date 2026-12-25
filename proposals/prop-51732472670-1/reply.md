```hypothesis
Family: label-lda — shrinkage Linear Discriminant Analysis (pooled-covariance Gaussian classifier) for fixed-size ordinal byte items.
Why: optdigits pixels are counts and digits are roughly Gaussian clouds around class means; LDA's shared-covariance fit is well-matched to n=2867 > d=64, and shrinkage (chosen on the tuning split) handles near-singular pixels. It is a true generative fit, unlike label-linear's SGD, so it should land near label-mlp16/label-gbdt accuracy. Inference is one multiply-add per (pixel,class): 640 FLOPs/item, far below label-gbdt's 41743 Ir/item and label-mlp16's 8686.
Failure signal: if tuned-shrinkage dev accuracy stays below label-linear (0.9613) or costs more than ~5000 Ir/item, the Gaussian/shared-covariance assumption is not buying anything and the family should be dropped.
```

```python
"""label-lda: shrinkage Linear Discriminant Analysis for label tasks with fixed-size ordinal byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Fits per-class means and a pooled within-class covariance, regularized as S + lam*trace(S)/d*I.
lam is chosen on the tuning split (last 20% of train.in in file order), then refit on all of train.
Weights: magic "LDA1", int32 d, int32 C, float32 W[C][d] (row-major), float32 b[C]; score_c = W_c . x + b_c."""
import json, struct, sys

import numpy as np

SEED = 1
GRID = [0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6, 0.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit(X, y, d, C, lam):
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    mu = np.zeros((C, d))
    for c in range(C):
        if (y == c).any():
            mu[c] = X[y == c].mean(axis=0)
    Zc = X - mu[y]
    S = (Zc.T @ Zc) / max(len(y) - C, 1)
    S = S + lam * (np.trace(S) / d) * np.eye(d)
    W = np.linalg.solve(S, mu.T).T                      # W_c = S^-1 mu_c
    b = -0.5 * np.einsum("ij,ij->i", mu, W) + np.log(np.maximum(cnt / len(y), 1e-12))
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    d, C = card["input"]["bytes"], card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    np.random.default_rng(SEED)  # fixed seed: family is deterministic by construction
    ntr = n - int(round(0.2 * n))                        # tuning split: last 20%, file order
    Xt, yt, Xv, yv = X[:ntr], y[:ntr], X[ntr:], y[ntr:]
    best_acc, lam = -1.0, GRID[0]
    for g in GRID:
        W, b = fit(Xt, yt, d, C, g)
        acc = float(((Xv @ W.T + b).argmax(axis=1) == yv).mean())
        if acc > best_acc:
            best_acc, lam = acc, g
    W, b = fit(X, y, d, C, lam)                          # retrain on all of train
    out = struct.pack("<4sii", b"LDA1", d, C) + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-lda inference: ./infer weights.bin in.rec N
 * Weights: "LDA1", int32 d, int32 C, float32 W[C][d], float32 b[C]. Output: one byte per record (argmax, first max wins). */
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
    if (nw < 12 || memcmp(wb, "LDA1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, C;
    memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (d < 1 || C < 1 || C > 256 || nw != 12 + 4L * ((long)C * d + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(wb + 12), *b = W + (long)C * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            const float *w = W + (long)c * d;
            float s = b[c];
            for (int j = 0; j < d; j++) s += w[j] * (float)xi[j];
            acc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```