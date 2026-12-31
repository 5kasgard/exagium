```hypothesis
Family: label-elm-rff — an Extreme Learning Machine: one fixed random ReLU layer (weights from a fixed seed, never trained) + a ridge-regression readout solved in closed form. Exported as per-byte additive lookup tables T[d][256][F] (T[j][v][f] = w[j][f]*v/16), so inference is just 64 table lookups/adds per feature, one max, and F*C multiply-adds — roughly 25–30k instructions per item at F=256, cheaper than label-gbdt's 41.7k.
Why it should do well: random ReLU features of the normalized 8x8 image span a rich nonlinear feature space; a ridge-solved readout on optdigits typically reaches 97.5–98.5%, above the linear (0.9613) and near/above gbdt (0.9791), while inference is a simple table walk. Hyperparameters (F, weight scale gamma) are chosen on the tuning split only, then refit on all of train with a fresh fixed seed — fully deterministic and byte-reproducible (closed-form solve, no epochs, no permutation order).
Failure mode: if the tuning-split grid shows random-feature ridge stuck below ~0.965 (features too coarse for 64-dim counts) or the chosen F must be large (>1024) to approach gbdt, the cost advantage evaporates and the family should be dropped.
```

```python
"""label-elm-rff: Extreme Learning Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: fresh default_rng(1) per fit, closed form)
One fixed random ReLU layer h = max(0, (x/16) @ W1 + b1), readout by ridge regression to one-hot
targets with intercept: solve (Z'Z + lam*I) W = Z'Y. No epochs, no data order dependence.
Hyperparameters (F, gamma) chosen on the tuning split (last 20% of train.in, file order), then refit on all train.
Weights: int32 magic 0x52464631, d, F, C; float32 T[d][256][F] (T[j][v][f] = W1[j][f]*v/16),
b1[F], W2[F][C], b2[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x52464631
GRID_F = (256, 512)
GRID_G = (0.5, 1.0, 2.0)
LAM = 0.03
SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_layer(d, F, gamma):
    rng = np.random.default_rng(SEED)
    W1 = rng.normal(0.0, gamma, (d, F))
    b1 = rng.uniform(-1.0, 1.0, F)
    return W1, b1


def fit_readout(X, y, W1, b1, C, lam):
    H = np.maximum(X @ W1 + b1, 0.0)
    Z = np.hstack([H, np.ones((H.shape[0], 1))])
    Y = np.zeros((H.shape[0], C))
    Y[np.arange(H.shape[0]), y] = 1.0
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    sol = np.linalg.solve(A, Z.T @ Y)
    return sol[:-1], sol[-1]


def accuracy(X, y, W1, b1, W2, b2):
    H = np.maximum(X @ W1 + b1, 0.0)
    return float((np.argmax(H @ W2 + b2, axis=1) == y).mean())


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float64) / 16.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C, n = X.shape[1], card["classes"], X.shape[0]
    m = n - n // 5  # tuning split: last 20% file order
    Xf, Xv, yf, yv = X[:m], X[m:], y[:m], y[m:]

    best = (-1.0, GRID_F[0], GRID_G[0])
    for F in GRID_F:
        for g in GRID_G:
            W1, b1 = make_layer(d, F, g)
            W2, b2 = fit_readout(Xf, yf, W1, b1, C, LAM)
            acc = accuracy(Xv, yv, W1, b1, W2, b2)
            if acc > best[0]:
                best = (acc, F, g)
    F, g = best[1], best[2]

    W1, b1 = make_layer(d, F, g)
    W2, b2 = fit_readout(X, y, W1, b1, C, LAM)

    vals = np.arange(256, dtype=np.float64) / 16.0
    T = (W1[:, None, :] * vals[None, :, None]).astype(np.float32)
    out = (struct.pack("<4i", MAGIC, d, F, C)
           + np.ascontiguousarray(T).astype("<f4").tobytes()
           + b1.astype("<f4").tobytes()
           + np.ascontiguousarray(W2).astype("<f4").tobytes()
           + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-elm-rff: ./infer weights.bin in.rec N
 * Fixed random ReLU layer via per-byte additive tables, ridge readout. Format: see train.py. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 1 || F < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)d * 256 * F + F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * F;
    const float *W2 = b1 + F, *b2 = W2 + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * (size_t)F);
    float *s = malloc(sizeof(float) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int f = 0; f < F; f++) acc[f] = b1[f];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * F;
            for (int f = 0; f < F; f++) acc[f] += t[f];
        }
        for (int f = 0; f < F; f++) if (acc[f] < 0.0f) acc[f] = 0.0f;
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int f = 0; f < F; f++) {
            float h = acc[f];
            const float *w = W2 + (long)f * C;
            for (int c = 0; c < C; c++) s[c] += h * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```