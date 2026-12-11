```hypothesis
We propose a polynomial feature expansion of degree 2 followed by logistic regression (family "label-poly2").
The 8x8 pixel grid has local correlations; quadratic features capture pairwise interactions between pixels,
which should improve accuracy over linear models. If dev accuracy does not exceed label-linear (0.9613)
or inference cost exceeds label-mlp16 (8685 Ir/item), the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def poly_features(X):
    """X: (n, d) float32, returns (n, D) with D = 1 + d + d*(d+1)//2"""
    n, d = X.shape
    D = 1 + d + d * (d + 1) // 2
    Phi = np.empty((n, D), dtype=np.float32)
    Phi[:, 0] = 1.0
    Phi[:, 1:1 + d] = X
    col = 1 + d
    for i in range(d):
        xi = X[:, i]
        for j in range(i, d):
            Phi[:, col] = xi * X[:, j]
            col += 1
    return Phi


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    # Convert to float32 in [0, 1] (original range 0..16)
    Xf = X.astype(np.float32) / 16.0

    # Polynomial features
    Phi = poly_features(Xf)          # (n, D)
    D = Phi.shape[1]

    # Standardize each feature
    mean = Phi.mean(axis=0)
    std = Phi.std(axis=0) + 1e-8
    Phi = (Phi - mean) / std

    n = Phi.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize weights
    W = rng.normal(0, 0.01, (D, C)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi, yy = Phi[idx], y[idx]
            # Softmax gradient
            scores = phi @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)   # (batch, C)

            gW = phi.T @ grad + L2 * W
            gb = grad.sum(axis=0)

            t += 1
            for p, gr, (m, v) in zip(params, [gW, gb], state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights file
    # Magic: 0x504F4C32 ("POL2" little-endian)
    # Format: int32 magic, d, D, C; float32 mean[D], std[D], W[D*C], b[C]
    magic = 0x504F4C32
    out = struct.pack("<4i", magic, d, D, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    long expected = 16L + 4L * (2L * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + D;
    const float *W    = std + D;
    const float *b    = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *phi = malloc(sizeof(float) * D);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build polynomial features
        phi[0] = 1.0f;
        for (int j = 0; j < d; j++) phi[1 + j] = (float)xi[j] / 16.0f;
        int col = 1 + d;
        for (int i1 = 0; i1 < d; i1++) {
            float xi1 = phi[1 + i1];
            for (int i2 = i1; i2 < d; i2++) {
                phi[col++] = xi1 * phi[1 + i2];
            }
        }

        // Normalize
        for (int j = 0; j < D; j++) phi[j] = (phi[j] - mean[j]) / std[j];

        // Compute scores
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int j = 0; j < D; j++) {
            float phij = phi[j];
            const float *wj = W + (long)j * C;
            for (int c = 0; c < C; c++) score[c] += phij * wj[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(phi); free(score);
    return 0;
}
```