```hypothesis
Family: label-poly2 (quadratic polynomial features + linear classifier)
Why: Optdigits pixels have strong local correlations; quadratic features capture pairwise interactions (strokes, corners) that a linear model misses. With only 64 inputs, the expansion to 2144 features stays tiny, enabling fast inference (~2k mults/item) while significantly boosting accuracy over linear (target >0.97).
Failure: Dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```

```python
"""label-poly2: quadratic polynomial features + linear softmax classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 200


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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Normalize per pixel (ordinal)
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std

    # Quadratic feature dimension: linear + upper-triangular pairwise
    feat_dim = d + d * (d + 1) // 2
    triu_i, triu_j = np.triu_indices(d)

    # Initialize weights
    W = (rng.uniform(-1, 1, (C, feat_dim)) * math.sqrt(6.0 / feat_dim)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    t = 0

    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            if t >= max_steps:
                break
            idx = order[s:s + BATCH]
            xb = Xn[idx]
            yb = y[idx]
            bs = xb.shape[0]

            # Build quadratic features for this batch
            # xb: (bs, d)
            XX = xb[:, :, None] * xb[:, None, :]          # (bs, d, d)
            quad = XX[:, triu_i, triu_j]                  # (bs, d*(d+1)/2)
            feats = np.concatenate([xb, quad], axis=1)    # (bs, feat_dim)

            # Forward: scores = feats @ W.T + b
            scores = feats @ W.T + b                      # (bs, C)
            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_scores = probs / bs                       # (bs, C)

            # Gradients
            grad_W = grad_scores.T @ feats + L2 * W        # (C, feat_dim)
            grad_b = grad_scores.sum(axis=0)               # (C,)
            grads = [grad_W, grad_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights.bin
    # Header: magic, d, C (int32)
    # Then mean[d], std[d] (float32)
    # Then W[C, feat_dim] (float32, row-major)
    # Then b[C] (float32)
    magic = 0x504F4C59  # "POLY"
    feat_dim = d + d * (d + 1) // 2
    header = struct.pack("<3i", magic, d, C)
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    body += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0..9).
 * Weights format: magic(4), d(4), C(4), mean[d](f4), std[d](f4), W[C][feat_dim](f4), b[C](f4).
 * feat_dim = d + d*(d+1)/2. */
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
    if (nw < 12 || hd[0] != 0x504F4C59) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 64 || C != 10) { fprintf(stderr, "unexpected d=%d C=%d\n", d, C); return 3; }
    int feat_dim = d + d * (d + 1) / 2;          // 64 + 2080 = 2144
    long expected = 12L + 4L * d * 2 + 4L * C * feat_dim + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    float *mean = (float *)(hd + 3);
    float *std  = mean + d;
    float *W    = std + d;                       // [C][feat_dim] row-major
    float *b    = W + (long)C * feat_dim;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feats = malloc(sizeof(float) * feat_dim);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            float m = mean[j], s = std[j];
            feats[j] = (s > 1e-6f) ? (v - m) / s : 0.0f;
        }
        // Quadratic features (upper triangle)
        int idx = d;
        for (int u = 0; u < d; u++) {
            float xu = feats[u];
            for (int v = u; v < d; v++) {
                feats[idx++] = xu * feats[v];
            }
        }
        // Scores
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *wrow = W + (long)c * feat_dim;
            for (int f = 0; f < feat_dim; f++) sum += feats[f] * wrow[f];
            scores[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```