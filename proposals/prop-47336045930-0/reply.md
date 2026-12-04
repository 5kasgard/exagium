```hypothesis
Family: label-rff (Random Fourier Features + linear head). 
Why: The 8x8 digit pixels have smooth non-linear boundaries; RFF approximates an RBF kernel, capturing interactions a linear model misses, while staying faster and smaller than an MLP. Deterministic fixed-frequency features avoid weight symmetry issues. 
Failure signal: dev accuracy ≤ 0.965 (does not meaningfully beat label-linear's 0.961).
```
```python
"""label-rff: Random Fourier Features approximating an RBF kernel, plus a linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x5246464C, d, D, C; float32 mean[d], std[d], W_rff[D][d], b_rff[D], W_lin[D][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen a priori, no tuning split used)
D = 128           # number of random Fourier features
SIGMA = 8.0       # RBF bandwidth
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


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
    rng = np.random.default_rng(SEED)

    # Standardize features (ordinal -> z-score)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xz = ((X - mean) / std).astype(np.float32)

    # Random Fourier Features: phi(x) = sqrt(2/D) * cos(W x + b)
    # W ~ N(0, 1/sigma^2), b ~ Uniform(0, 2pi)
    W_rff = rng.normal(0.0, 1.0 / SIGMA, size=(D, d)).astype(np.float32)
    b_rff = rng.uniform(0.0, 2.0 * math.pi, size=D).astype(np.float32)
    scale = math.sqrt(2.0 / D)

    # Compute features for all training data
    Z = np.cos(Xz @ W_rff.T + b_rff) * scale  # (n, D)

    # Linear head with Adam (same as label-linear)
    n, k = Z.shape
    W_lin = np.zeros((k, C), np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W_lin + b_lin
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W_lin, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    magic = 0x5246464C  # 'RFFL'
    out = struct.pack("<4i", magic, d, D, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_rff.astype("<f4").tobytes()
    out += b_rff.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output: one byte class index (argmax).
 * Weights format (little-endian):
 *   int32 magic=0x5246464C, d, D, C
 *   float32 mean[d], std[d]
 *   float32 W_rff[D][d] (row-major)
 *   float32 b_rff[D]
 *   float32 W_lin[D][C] (row-major)
 *   float32 b_lin[C] */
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
    if (nw < 16 || hd[0] != 0x5246464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d <= 0 || D <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (2L * d + (long)D * d + D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W_rff = std + d;
    const float *b_rff = W_rff + (long)D * d;
    const float *W_lin = b_rff + D;
    const float *b_lin = W_lin + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);
    float scale = sqrtf(2.0f / D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Standardize and compute RFF: z = scale * cos(W_rff * x_std + b_rff)
        for (int u = 0; u < D; u++) {
            float sum = b_rff[u];
            const float *w = W_rff + (long)u * d;
            for (int j = 0; j < d; j++) {
                float xstd = (xi[j] - mean[j]) / std[j];
                sum += w[j] * xstd;
            }
            z[u] = scale * cosf(sum);
        }

        // Linear head: scores = z @ W_lin + b_lin
        for (int c = 0; c < C; c++) scores[c] = b_lin[c];
        for (int u = 0; u < D; u++) {
            float zu = z[u];
            if (zu == 0.0f) continue;
            const float *w = W_lin + (long)u * C;
            for (int c = 0; c < C; c++) scores[c] += zu * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```