```hypothesis
Family: label-poly2 (degree-2 polynomial feature expansion + linear model).
Why: 8x8 digit pixels have strong pairwise correlations (strokes, curves) that a linear model misses.
Explicit degree-2 features (2145 dims) capture these at ~2x label-linear's compute, far cheaper than MLP/GBDT.
Failure signal: dev accuracy ≤ 0.9613 (label-linear's score) or Ir/item > 12000 (2× label-linear).
```

```python
"""label-poly2: Linear model on degree-2 polynomial features (z-scored ordinal bytes).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only. Exports: magic 0x504F4C32, d, C,
mu[d], sigma[d], bias[C], W_lin[C][d], W_quad[C][d*(d+1)//2] (upper-triangular, row-major)."""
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
    d = X.shape[1]
    C = card["classes"]
    assert all(t == "ordinal" for t in card["input"]["types"]), "poly2 expects ordinal only"

    rng = np.random.default_rng(SEED)

    # z-score per feature
    mu = X.mean(axis=0).astype(np.float32)
    sigma = X.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    Z1 = ((X.astype(np.float32) - mu) / sigma)  # (n, d)

    # Build degree-2 feature matrix: [1, z_i, z_i*z_j (i<=j)]
    n = Z1.shape[0]
    quad_dim = d * (d + 1) // 2
    D = 1 + d + quad_dim
    Z = np.empty((n, D), dtype=np.float32)
    Z[:, 0] = 1.0  # bias
    Z[:, 1:1+d] = Z1
    col = 1 + d
    for i in range(d):
        for j in range(i, d):
            Z[:, col] = Z1[:, i] * Z1[:, j]
            col += 1
    assert col == D

    # Adam on linear model
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)  # actually bias is in W[0], but keep separate for export
    # We'll use W[0] as bias, so initialize it to 0
    W[0] = 0.0

    m = np.zeros_like(W)
    v = np.zeros_like(W)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # logits = z @ W  (BATCH, C)
            logits = z @ W
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (z.T @ probs) / len(yy)  # (D, C)
            grad += L2 * W
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: bias = W[0], linear = W[1:1+d], quad = W[1+d:]
    bias = W[0].astype("<f4")
    W_lin = W[1:1+d].astype("<f4")
    W_quad = W[1+d:].astype("<f4")

    out = struct.pack("<3i", MAGIC, d, C)
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    out += bias.tobytes()
    out += W_lin.tobytes()
    out += W_quad.tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 infer: ./infer weights.bin in.rec N
 * Input: d bytes (ordinal 0..255). Output: 1 byte class index.
 * Weights: magic, d, C, mu[d], sigma[d], bias[C], W_lin[C][d], W_quad[C][d*(d+1)/2] */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wb;
    if (nw < 12 || hdr[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdr[1], C = hdr[2];
    if (d != 64 || C != 10) { fprintf(stderr, "unexpected d=%d C=%d\n", d, C); return 3; }
    int quad_dim = d * (d + 1) / 2;
    long expected = 12L + 4L * (2 * d + C + C * d + C * quad_dim);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hdr + 3);
    const float *sigma = mu + d;
    const float *bias = sigma + d;
    const float *W_lin = bias + C;
    const float *W_quad = W_lin + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = (float *)malloc(sizeof(float) * d);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) / sigma[j];
        }

        // compute scores
        for (int c = 0; c < C; c++) {
            float s = bias[c];
            // linear
            const float *wl = W_lin + (long)c * d;
            for (int j = 0; j < d; j++) s += wl[j] * z[j];
            // quadratic (upper triangular)
            const float *wq = W_quad + (long)c * quad_dim;
            int idx = 0;
            for (int j = 0; j < d; j++) {
                float zj = z[j];
                for (int k2 = j; k2 < d; k2++) {
                    s += wq[idx++] * zj * z[k2];
                }
            }
            scores[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```