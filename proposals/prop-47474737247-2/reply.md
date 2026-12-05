```hypothesis
Factorization Machine (FM) with k=8 latent dimensions. Captures all pairwise feature interactions via low-rank factorization, crucial for categorical tabular data where feature combinations (e.g., education×occupation) are predictive. Should beat linear (0.8524) and approach GBDT (0.8664) at lower inference cost than MLP/GBDT. Failure: dev accuracy ≤ 0.853 or inference cost > 2× linear.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: per-byte linear weights + per-byte latent vectors (dim k).
Exported: magic 0x464D3130, d, k, C; float32 linear[d][256][C], latent[d][256][k], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, L2_LATENT, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 1e-5, 256, 800000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_grad(logits, y):
    # logits: (B, C), y: (B,)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Linear weights: (d, 256, C)
    linear = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    # Latent vectors: (d, 256, K)
    latent = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)

    # Adam state
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_lat, v_lat = np.zeros_like(latent), np.zeros_like(latent)
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]  # (B, d)
            yb = y[idx]  # (B,)
            B = len(yb)

            # Gather linear and latent for active features
            # linear_part: (B, C) = sum_j linear[j, xb[:,j], :]
            # latent_part: (B, K) = sum_j latent[j, xb[:,j], :]
            lin_acc = np.zeros((B, C), dtype=np.float32)
            lat_acc = np.zeros((B, K), dtype=np.float32)
            lat_sq_acc = np.zeros((B, K), dtype=np.float32)

            for j in range(d):
                xj = xb[:, j]  # (B,)
                lin_acc += linear[j, xj]      # (B, C)
                lat_acc += latent[j, xj]      # (B, K)
                lat_sq_acc += latent[j, xj] ** 2  # (B, K)

            # FM pairwise term: 0.5 * sum_f (lat_acc[:,f]^2 - lat_sq_acc[:,f])
            pairwise = 0.5 * ((lat_acc ** 2 - lat_sq_acc).sum(axis=1))  # (B,)

            logits = lin_acc + bias + pairwise[:, None]  # (B, C)

            grad = softmax_grad(logits, yb)  # (B, C)

            # Gradients
            # dL/dlinear[j, v, c] = sum_{i: xb[i,j]=v} grad[i, c] + L2 * linear[j, v, c]
            # dL/dlatent[j, v, f] = sum_{i: xb[i,j]=v} (lat_acc[i, f] - latent[i, j, v, f]) * sum_c grad[i, c] + L2_LATENT * latent[j, v, f]
            # dL/dbias[c] = sum_i grad[i, c]

            g_linear = np.zeros_like(linear)
            g_latent = np.zeros_like(latent)
            g_bias = grad.sum(axis=0).astype(np.float32)

            # Sum of grad over classes for latent gradient
            grad_sum = grad.sum(axis=1)  # (B,)

            for j in range(d):
                xj = xb[:, j]
                # Linear gradient
                for c in range(C):
                    np.add.at(g_linear[j, :, c], xj, grad[:, c])
                g_linear[j] += L2 * linear[j]

                # Latent gradient: (lat_acc[i, f] - latent[j, xj[i], f]) * grad_sum[i]
                # For each sample i, feature j, latent dim f
                # Vectorized: for each f, we need to add (lat_acc[i,f] - latent[j, xj[i], f]) * grad_sum[i] to g_latent[j, xj[i], f]
                for f in range(K):
                    # val = (lat_acc[:, f] - latent[j, xj, f]) * grad_sum
                    val = (lat_acc[:, f] - latent[j, xj, f]) * grad_sum
                    np.add.at(g_latent[j, :, f], xj, val)
                g_latent[j] += L2_LATENT * latent[j]

            t += 1
            # Adam updates
            corr1 = 1 - beta1 ** t
            corr2 = 1 - beta2 ** t
            for param, grad, m, v in [(linear, g_linear, m_lin, v_lin),
                                       (latent, g_latent, m_lat, v_lat),
                                       (bias, g_bias, m_bias, v_bias)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / corr1
                v_hat = v / corr2
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    # Magic, d, k, C
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    # Linear: (d, 256, C) -> flat
    out += linear.astype("<f4").tobytes()
    # Latent: (d, 256, K) -> flat
    out += latent.astype("<f4").tobytes()
    # Bias: (C,)
    out += bias.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for tabular label tasks.
 * ./infer weights.bin in.rec N
 * Weights format: magic(0x464D3130), d, k, C; float32 linear[d][256][C], latent[d][256][k], bias[C].
 * Each input record is d bytes; output is one byte: argmax class. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + (size_t)d * 256 * C * 4 + (size_t)d * 256 * K * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *latent = linear + (size_t)d * 256 * C;
    const float *bias = latent + (size_t)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lat_acc = calloc(K, sizeof(float));
    float *lat_sq_acc = calloc(K, sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Reset accumulators
        for (int f = 0; f < K; f++) { lat_acc[f] = 0.0f; lat_sq_acc[f] = 0.0f; }
        for (int c = 0; c < C; c++) scores[c] = bias[c];

        // Sum linear and latent for active features
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_ptr = linear + ((size_t)j * 256 + v) * C;
            const float *lat_ptr = latent + ((size_t)j * 256 + v) * K;
            for (int c = 0; c < C; c++) scores[c] += lin_ptr[c];
            for (int f = 0; f < K; f++) {
                float lv = lat_ptr[f];
                lat_acc[f] += lv;
                lat_sq_acc[f] += lv * lv;
            }
        }

        // Pairwise interaction term
        for (int f = 0; f < K; f++) {
            float pairwise = 0.5f * (lat_acc[f] * lat_acc[f] - lat_sq_acc[f]);
            for (int c = 0; c < C; c++) scores[c] += pairwise;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```