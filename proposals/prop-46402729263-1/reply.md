```hypothesis
Family: label-poly2 – linear model on degree-2 polynomial features of standardized inputs.
Why: optdigits pixels have strong pairwise interactions (strokes, loops) that a linear model misses. Adding all 2080 pairwise products (plus 64 linear + bias) gives 2145 features, still small enough for fast inference. A logistic regression on this expansion should exceed label-linear’s 96.1% and approach the 97.9% of gbdt/mlp, while keeping CPU cost low (~21k multiply-adds/item).
Failure signal: dev accuracy ≤ 97.0% would indicate that degree-2 interactions alone are insufficient without deeper non-linearity.
```

```python
"""label-poly2: linear model on degree-2 polynomial features (standardized ordinal bytes).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x594C4F50, d, C, D; float32 mean[d], inv_std[d]; float32 W[C][D] (row-major)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def expand_poly2(X_std):
    """X_std: (n, d) standardized. Return (n, D) with D = 1 + d + d*(d+1)//2."""
    n, d = X_std.shape
    D = 1 + d + d * (d + 1) // 2
    Phi = np.empty((n, D), dtype=np.float32)
    Phi[:, 0] = 1.0  # bias
    Phi[:, 1:1 + d] = X_std
    col = 1 + d
    for i in range(d):
        for j in range(i, d):
            Phi[:, col] = X_std[:, i] * X_std[:, j]
            col += 1
    assert col == D
    return Phi


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]

    # Standardize per feature (ordinal)
    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_std = (X - mean) / std

    # Polynomial expansion
    Phi = expand_poly2(X_std.astype(np.float32))
    n, D = Phi.shape

    # Initialize weights
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi, yy = Phi[idx], y[idx]
            logits = phi @ W + b
            g = softmax_grad(logits, yy)
            grad_W = phi.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    inv_std = (1.0 / std).astype(np.float32)
    mean32 = mean.astype(np.float32)
    W_out = W.T.astype("<f4")  # row-major: C x D
    b_out = b.astype("<f4")
    magic = 0x594C4F50  # "POLY" little-endian
    header = struct.pack("<4i", magic, d, C, D)
    body = mean32.tobytes() + inv_std.tobytes() + W_out.tobytes() + b_out.tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 infer: ./infer weights.bin in.rec N
 * Input record: d bytes (64). Output: one byte class (0..9).
 * Weights: magic 0x594C4F50, d, C, D; float32 mean[d], inv_std[d]; float32 W[C][D], b[C].
 * Features: 1, standardized x_i, x_i*x_j (i<=j). D = 1 + d + d*(d+1)/2. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x594C4F50) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], D = hd[3];
    if (d != 64 || C != 10 || D != 1 + d + d * (d + 1) / 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 16L + 4L * (2L * d + (long)C * D + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + d;
    const float *W = inv_std + d;               // size C * D (row-major)
    const float *b = W + (long)C * D;           // size C

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * D);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Standardize and build polynomial features
        feat[0] = 1.0f; // bias
        for (int j = 0; j < d; j++) {
            float v = (xi[j] - mean[j]) * inv_std[j];
            feat[1 + j] = v;
        }
        int col = 1 + d;
        for (int i1 = 0; i1 < d; i1++) {
            for (int i2 = i1; i2 < d; i2++) {
                feat[col++] = feat[1 + i1] * feat[1 + i2];
            }
        }
        // Compute scores
        for (int c = 0; c < C; c++) {
            const float *w = W + (long)c * D;
            float sum = b[c];
            for (int j = 0; j < D; j++) sum += w[j] * feat[j];
            score[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```