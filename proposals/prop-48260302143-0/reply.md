```hypothesis
Family: label-poly2 (degree-2 polynomial expansion + linear multinomial logistic regression).
Why: Pixel interactions (strokes, corners) matter for 8x8 digits; a linear model on z-scored pixels + all pairwise products captures this non-linearity while staying small (2144 features). Exact inference is a few thousand FLOPs/item, far cheaper than trees or k-NN.
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or instructions/item > 2× label-linear.
```

```python
"""label-poly2: polynomial degree-2 expansion (all pairwise products) + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic 0x504F4C59, d, C, M; float32 mean[d], std[d], W[M][C], bias[C] (M = d + d*(d+1)/2)."""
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


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    # All features are ordinal per the card
    rng = np.random.default_rng(SEED)

    # Z-score each feature
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((X - mean) / std).astype(np.float32)  # (n, d)

    # Build polynomial features: linear + pairwise (i <= j)
    n = Z.shape[0]
    M = d + d * (d + 1) // 2
    Zpoly = np.empty((n, M), dtype=np.float32)
    Zpoly[:, :d] = Z
    col = d
    for i in range(d):
        for j in range(i, d):
            Zpoly[:, col] = Z[:, i] * Z[:, j]
            col += 1

    # Initialize weights
    k = M
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [W, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zpoly[idx], y[idx]
            # Softmax gradient
            scores = z @ W + bias
            scores -= scores.max(axis=1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            # Gradients
            grad_W = z.T @ grad + L2 * W
            grad_bias = grad.sum(axis=0)
            grads = [grad_W, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Header: magic, d, C, M
    header = struct.pack("<4i", MAGIC, d, C, M)
    body = mean.tobytes() + std.tobytes() + W.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class (argmax).
 * Weights format: magic 0x504F4C59, d, C, M; float32 mean[d], std[d], W[M][C], bias[C].
 * M = d + d*(d+1)/2. */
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
    if (nw < 16 || hd[0] != 0x504F4C59) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], M = hd[3];
    if (C < 1 || C > 256 || d != 64 || M != d + d*(d+1)/2) {
        fprintf(stderr, "bad weights dimensions\n"); return 3;
    }
    long expected = 16 + 4L * (2L * d + (long)M * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *bias = W + (long)M * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];

        // Compute scores = bias + sum_f W[f][c] * feature_f
        for (int c = 0; c < C; c++) scores[c] = bias[c];

        // Linear part
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            if (zj == 0.0f) continue;
            const float *w = W + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += zj * w[c];
        }

        // Pairwise part (i <= j)
        int idx = d;
        for (int i1 = 0; i1 < d; i1++) {
            float zi = z[i1];
            if (zi == 0.0f) {
                idx += (d - i1); // skip zero products
                continue;
            }
            for (int j = i1; j < d; j++) {
                float prod = zi * z[j];
                if (prod != 0.0f) {
                    const float *w = W + (long)idx * C;
                    for (int c = 0; c < C; c++) scores[c] += prod * w[c];
                }
                idx++;
            }
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```