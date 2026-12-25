```hypothesis
Family: label-svm — a linear multiclass soft-margin SVM (Crammer–Singer hinge) trained by deterministic Pegasos SGD, exported in the same per-byte lookup-table format as label-linear (H=0).

Why it should do well: optdigits is nearly linearly separable after z-scoring; a max-margin classifier regularized by hinge loss typically beats logistic-regression training on the same features (label-linear is 0.9613), and should land near label-mlp16 (0.9770) at roughly half its cost, since inference is one table lookup + add per byte (≈5k Ir/item vs 8.7k). The regularization strength λ is chosen by an internal deterministic sweep on the card's tuning split (last 20% of train.in), then retrained on all of train, per the rules.

What would show it does not: if on the tuning split the best SVM accuracy is at or below label-linear's, or if dev accuracy after the sweep is <0.9770 at >5k Ir/item, the margin-based training is not buying anything over the existing families and the family should be dropped.
```

```python
"""label-svm: multiclass linear SVM (Crammer-Singer hinge) trained with Pegasos SGD for label tasks
with fixed-size byte items. Deterministic (seed 1, single thread, stdlib+numpy only).
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding by the card's per-byte types: ordinal z-scored, categorical one-hot over training values.
An intercept is appended as an extra feature (unregularized). lambda is chosen on the card's tuning
split (last 20% of train.in, file order) from a fixed deterministic grid, then the model is retrained
on all of train. Weights use the table format: int32 magic 0x54424C31, d, H=0, C; float32 T[d][256][C],
b1[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LAMBDAS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
SAMPLES = 400000          # Pegasos update budget per training run
MAX_EPOCHS = 140


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode(X, types):
    """Per-byte encoding matrices (256 x w_j) from training data."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append((((np.arange(256) - mu) / sd) / 4.0)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def design(enc, X):
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float64)


def pegasos(Z, y, C, lam, seed, samples, max_epochs):
    n, k = Z.shape
    Zc = np.concatenate([Z, np.ones((n, 1))], axis=1)      # intercept feature
    W = np.zeros((k + 1, C), np.float64)
    rng = np.random.default_rng(seed)
    t = 0
    for _ in range(min(max_epochs, math.ceil(samples / n))):
        order = rng.permutation(n)
        for i in order:
            t += 1
            tau = 1.0 / (lam * t)
            s = Zc[i] @ W                                   # scores, C
            yi = y[i]
            s_rest = s.copy(); s_rest[yi] = -np.inf
            ystar = int(np.argmax(s_rest))
            if 1.0 + s[ystar] - s[yi] > 0:
                coef = tau * Zc[i]
                W[:, yi] += coef
                W[:, ystar] -= coef
            W[:-1] *= (1.0 - tau * lam)                     # shrink features only
    return W


def accuracy(W, Z, y):
    return float((Z @ W[:-1] + W[-1]).argmax(axis=1) == y).mean if False else float(np.mean((Z @ W[:-1] + W[-1]).argmax(axis=1) == y))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    n_tune = n - (4 * n) // 5                                # last 20% in file order
    enc = encode(X, card["input"]["types"])
    Z = design(enc, X)

    # choose lambda on the tuning split only (first 80% trains, last 20% validates)
    best_lam, best_acc = LAMBDAS[0], -1.0
    for lam in LAMBDAS:
        W = pegasos(Z[:n - n_tune], y[:n - n_tune], C, lam, SEED, 200000, 60)
        a = accuracy(W, Z[n - n_tune:], y[n - n_tune:])
        if a > best_acc + 1e-12:
            best_acc, best_lam = a, lam

    W = pegasos(Z, y, C, best_lam, SEED, SAMPLES, MAX_EPOCHS)

    # fold per-byte encodings into lookup tables: T[j][v][c] = E_j[v] * W[j_block, c]
    off, T = 0, []
    for E in enc:
        T.append((E @ W[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    out = (struct.pack("<4i", 0x54424C31, d, 0, C)
           + np.stack(T).astype("<f4").tobytes()
           + W[-1].astype(np.float32).astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-svm: linear multiclass SVM (table format, H=0). ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format: int32 magic 0x54424C31, d, H, C; float32 T[d][256][W], b1[W] (W = H, or C for linear). */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (H != 0) { fprintf(stderr, "label-svm is linear only\n"); return 3; }
    if (C < 1 || C > 256 || d < 1 ||
        nw != 16 + 4L * ((long)d * 256 * W + W)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = b1[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) s[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```