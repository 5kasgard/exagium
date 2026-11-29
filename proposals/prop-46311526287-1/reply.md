```hypothesis
Family: label-poly2 – logistic regression on degree-2 polynomial features (all pairwise interactions) of standardized pixels.
Why: Optdigits pixels have strong local correlations (strokes); quadratic terms capture interactions that linear models miss, while staying a linear model in the expanded space so inference stays fast (~20k multiply-adds/item).
Failure: If dev accuracy ≤ 0.9613 (label-linear), the extra features don't justify the cost.
```
```python
"""label-poly2: logistic regression with degree-2 polynomial features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C59  # "POLY"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def expand(X, mean, std):
    """X: n x d (standardized). Return n x (1 + d + d*(d+1)//2) with constant column first."""
    n, d = X.shape
    D = d * (d + 1) // 2
    Z = np.empty((n, 1 + d + D), dtype=np.float32)
    Z[:, 0] = 1.0
    Z[:, 1:1+d] = X
    col = 1 + d
    for i in range(d):
        for j in range(i, d):
            Z[:, col] = X[:, i] * X[:, j]
            col += 1
    return Z

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # Standardize per feature on full training set
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_std = ((X - mean) / std).astype(np.float32)

    # Expand to polynomial features
    Z = expand(X_std, mean, std)  # n x (D+1)
    D_plus1 = Z.shape[1]

    # Initialize weights (D+1) x C
    rng = np.random.default_rng(SEED)
    scale = math.sqrt(6.0 / D_plus1)
    W = (rng.uniform(-1, 1, (D_plus1, C)) * scale).astype(np.float32)

    # Adam state
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            scores = z @ W
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (z.T @ probs) / len(yy) + L2 * W
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    D = d * (d + 1) // 2
    header = struct.pack("<4I", MAGIC, d, D, C)
    body = mean.tobytes() + std.tobytes() + W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels 0..16). Output: one byte class 0..9. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x504F4C59) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], D = hdr[2], C = hdr[3];
    if (C < 1 || C > 256 || d != 64 || D != d*(d+1)/2) { fprintf(stderr, "bad dims\n"); return 3; }
    int D_plus1 = 1 + d + D;
    long expected = 16 + 8L*d + 4L*D_plus1*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hdr + 4);
    const float *std  = mean + d;
    const float *W    = std + d;  // row-major: (D+1) x C

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *x_std = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) x_std[j] = (xi[j] - mean[j]) / std[j];

        // Initialize with bias (first row of W)
        for (int c = 0; c < C; c++) scores[c] = W[c];

        // Linear terms
        for (int j = 0; j < d; j++) {
            float xj = x_std[j];
            const float *wrow = W + (1 + j) * C;
            for (int c = 0; c < C; c++) scores[c] += xj * wrow[c];
        }

        // Quadratic terms
        int idx = 1 + d;
        for (int i = 0; i < d; i++) {
            for (int j = i; j < d; j++) {
                float prod = x_std[i] * x_std[j];
                const float *wrow = W + idx * C;
                for (int c = 0; c < C; c++) scores[c] += prod * wrow[c];
                idx++;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```