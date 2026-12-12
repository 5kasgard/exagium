```hypothesis
We propose a Factorization Machine family "label-fm" with embedding size K=4. FMs capture pairwise feature interactions efficiently, which is crucial for tabular data like Adult where interactions (e.g., education×occupation) are known to matter. The model should beat label-linear (0.8524) and approach label-mlp16 (0.8591) while keeping inference cost low (O(d·K) per item). If dev accuracy is below 0.8524 or inference cost exceeds label-linear by more than 2×, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D4231, d, K, C; float32 bias[C], linear[C][d][256], emb[C][d][256][K]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
K = 4  # embedding size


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
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    bias = np.zeros(C, np.float32)
    linear = (rng.normal(0, 0.01, (C, d, 256))).astype(np.float32)
    emb = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)

    # Adam state
    params = [bias, linear, emb]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass
            scores = np.zeros((B, C), np.float32)
            S = np.zeros((B, C, K), np.float32)  # sum of embeddings per class
            for c in range(C):
                scores[:, c] = bias[c]
                for i in range(d):
                    v_idx = xb[:, i]
                    scores[:, c] += linear[c, i, v_idx]
                    S[:, c] += emb[c, i, v_idx]
            # Pairwise interactions: 0.5 * (S^2 - sum(v^2))
            for c in range(C):
                sq_sum = 0.0
                for i in range(d):
                    v_idx = xb[:, i]
                    sq_sum += np.sum(emb[c, i, v_idx] ** 2, axis=1)
                inter = 0.5 * (np.sum(S[:, c] ** 2, axis=1) - sq_sum)
                scores[:, c] += inter

            # Softmax cross-entropy gradient
            max_s = np.max(scores, axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B  # (B, C)

            # Gradients
            grad_bias = np.zeros_like(bias)
            grad_linear = np.zeros_like(linear)
            grad_emb = np.zeros_like(emb)

            for c in range(C):
                g = probs[:, c]  # (B,)
                grad_bias[c] = np.sum(g)
                # linear gradients
                for i in range(d):
                    v_idx = xb[:, i]
                    np.add.at(grad_linear[c, i], v_idx, g)
                # embedding gradients
                # Compute S_c for this class
                S_c = S[:, c]  # (B, K)
                for i in range(d):
                    v_idx = xb[:, i]
                    v_i = emb[c, i, v_idx]  # (B, K)
                    # grad = g[:, None] * (S_c - v_i)
                    g_exp = g[:, None]
                    diff = S_c - v_i
                    np.add.at(grad_emb[c, i], v_idx, g_exp * diff)

            # L2 regularization
            grad_bias += L2 * bias
            grad_linear += L2 * linear
            grad_emb += L2 * emb

            grads = [grad_bias, grad_linear, grad_emb]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x464D4231  # "FMB1"
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class. */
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
    if (nw < 16 || hd[0] != 0x464D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L
        + 4L * C
        + 4L * C * d * 256
        + 4L * C * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *emb = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * C * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = bias[c];
            for (int f = 0; f < K; f++) S[c * K + f] = 0.0f;
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                scores[c] += linear[((long)c * d + j) * 256 + v];
                const float *e = emb + (((long)c * d + j) * 256 + v) * K;
                for (int f = 0; f < K; f++) S[c * K + f] += e[f];
            }
        }

        for (int c = 0; c < C; c++) {
            float sq_sum = 0.0f;
            for (int j = 0; j < d; j++) {
                unsigned char v = xi[j];
                const float *e = emb + (((long)c * d + j) * 256 + v) * K;
                for (int f = 0; f < K; f++) sq_sum += e[f] * e[f];
            }
            float S_sq = 0.0f;
            for (int f = 0; f < K; f++) S_sq += S[c * K + f] * S[c * K + f];
            scores[c] += 0.5f * (S_sq - sq_sum);
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```