```hypothesis
Family: poly2-logistic (degree-2 polynomial logistic regression).  
Why: Optdigits pixels have strong spatial interactions (strokes, corners); a quadratic decision boundary captures these without hidden layers or trees. It extends label-linear with all pairwise pixel products (2145 features), trained with the same Adam/L2 recipe.  
Failure signal: dev accuracy ≤ 0.9613 (label-linear) means interactions don't help or overfitting dominates despite regularization.
```
```python
"""Poly2-logistic: degree-2 polynomial logistic regression for ordinal byte inputs.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x504F4C32, d, C, nfeat; float32 mean[d], std[d], W[nfeat*C] (row-major)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C32  # "POL2"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # z-score per pixel (all ordinal)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # Polynomial features: 1 (bias) + d linear + d*(d+1)/2 quadratic = nfeat
    nfeat = 1 + d + d * (d + 1) // 2
    Phi = np.empty((n, nfeat), dtype=np.float32)
    Phi[:, 0] = 1.0
    Phi[:, 1:1 + d] = Z
    col = 1 + d
    for i in range(d):
        for j in range(i, d):
            Phi[:, col] = Z[:, i] * Z[:, j]
            col += 1
    assert col == nfeat

    # Multinomial logistic regression with Adam
    rng = np.random.default_rng(SEED)
    # Xavier init for features ~1/sqrt(nfeat)
    scale = math.sqrt(6.0 / nfeat)
    W = rng.uniform(-scale, scale, (nfeat, C)).astype(np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = Phi[idx], y[idx]
            # forward
            S = Xb @ W  # (B, C)
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yb)), yb] -= 1.0
            grad = (Xb.T @ P).astype(np.float32) / len(yb) + L2 * W
            # Adam step
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    out = struct.pack("<4I", MAGIC, d, C, nfeat)
    out += mu.astype(np.float32).tobytes()
    out += sd.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Poly2-logistic inference: ./infer weights.bin in.rec N
 * Each input record: d bytes (pixels). Output: one byte class (argmax).
 * Weights: magic(0x504F4C32), d, C, nfeat; float32 mean[d], std[d], W[nfeat*C] row-major. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], nfeat = hd[3];
    if (d <= 0 || C <= 0 || C > 256 || nfeat != 1 + d + d * (d + 1) / 2) {
        fprintf(stderr, "bad header dims\n"); return 3;
    }
    long expect = 16L + 4L * d * 2 + 4L * nfeat * C;
    if (nw != expect) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expect); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W = std + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * nfeat);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];

        // polynomial features
        phi[0] = 1.0f;
        memcpy(phi + 1, z, d * sizeof(float));
        int col = 1 + d;
        for (int u = 0; u < d; u++) {
            for (int v = u; v < d; v++) {
                phi[col++] = z[u] * z[v];
            }
        }

        // scores = phi^T W
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int f = 0; f < nfeat; f++) sum += phi[f] * W[(long)f * C + c];
            scores[c] = sum;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```