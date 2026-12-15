```hypothesis
Family: label-lda (Linear Discriminant Analysis with diagonal shrinkage).
Why: Optdigits classes are approximately Gaussian with shared covariance; LDA is the Bayes-optimal linear classifier under this assumption and often outperforms discriminative logistic regression on small datasets. It has identical inference cost to label-linear (one matrix multiply via lookup tables).
Failure: If dev accuracy ≤ 0.9613 (label-linear) or inference cost exceeds label-linear.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LAMBDAS = [0.01, 0.1, 0.3, 0.5, 0.7, 0.9]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_ordinal(X, types):
    n, d = X.shape
    Z = np.zeros((n, d), dtype=np.float64)
    encoders = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu = v.mean()
            sd = v.std()
            if sd == 0:
                sd = 1.0
            Z[:, j] = (v - mu) / sd
            encoders.append((mu, sd))
        else:
            raise ValueError("Only ordinal supported")
    return Z, encoders


def train_lda(Z, y, C, lam):
    n, d = Z.shape
    priors = np.zeros(C)
    means = np.zeros((C, d))
    for c in range(C):
        mask = (y == c)
        nc = mask.sum()
        priors[c] = nc / n
        means[c] = Z[mask].mean(axis=0)
    Sigma = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        Zc = Z[mask] - means[c]
        Sigma += Zc.T @ Zc
    Sigma /= (n - C)
    diag = np.diag(np.diag(Sigma))
    Sigma_reg = (1 - lam) * Sigma + lam * diag
    Sigma_reg += 1e-10 * np.eye(d)
    W = np.linalg.solve(Sigma_reg, means.T)
    b = np.zeros(C)
    for c in range(C):
        b[c] = -0.5 * means[c] @ W[:, c] + math.log(priors[c] + 1e-12)
    return W, b


def build_lookup_tables(encoders, W, C):
    d = len(encoders)
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j, (mu, sd) in enumerate(encoders):
        scale = 1.0 / sd
        wj = W[j, :]
        for v in range(256):
            z = (v - mu) * scale
            T[j, v, :] = z * wj
    return T


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]

    n = len(X_all)
    n_val = n // 5
    X_train, y_train = X_all[:-n_val], y_all[:-n_val]
    X_val, y_val = X_all[-n_val:], y_all[-n_val:]

    Z_train, encoders = encode_ordinal(X_train, types)
    Z_val, _ = encode_ordinal(X_val, types)

    best_acc = -1.0
    best_lam = LAMBDAS[0]
    for lam in LAMBDAS:
        W, b = train_lda(Z_train, y_train, C, lam)
        scores = Z_val @ W + b
        preds = scores.argmax(axis=1)
        acc = (preds == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_lam = lam

    Z_all, encoders = encode_ordinal(X_all, types)
    W, b = train_lda(Z_all, y_all, C, best_lam)
    T = build_lookup_tables(encoders, W, C)

    d = card["input"]["bytes"]
    H = 0
    magic = 0x54424C31
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```