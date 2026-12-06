```hypothesis
Factorization Machine (FM) with a small interaction dimension (K=8) captures pairwise feature interactions
crucial for tabular data like Adult, while keeping inference fast (O(d·K) per item). It should exceed
label-linear's 0.8524 accuracy with similar CPU cost. If dev accuracy ≤ 0.8524, interactions aren't
helping or K is too small.
```

```python
"""Factorization Machine for tabular label tasks: linear + pairwise factorized interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Exports: magic 0x464D2D31, d, K; float32 bias, linear[d*256], inter[d*256*K]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters: bias, linear[d*256], inter[d*256*K]
    bias = np.float32(0.0)
    linear = np.zeros(d * 256, dtype=np.float32)
    inter = (rng.normal(0, 0.01, (d * 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_int, v_int = np.zeros_like(inter), np.zeros_like(inter)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward
            # Linear part
            lin_out = bias + np.sum(linear[xb.ravel()].reshape(B, d), axis=1)
            # Interaction part: 0.5*(||sum v_i||^2 - sum ||v_i||^2)
            v = inter[xb.ravel()].reshape(B, d, K)          # (B, d, K)
            sum_v = np.sum(v, axis=1)                       # (B, K)
            sum_sq = np.sum(v * v, axis=(1, 2))             # (B,)
            sq_sum_v = np.sum(sum_v * sum_v, axis=1)        # (B,)
            inter_out = 0.5 * (sq_sum_v - sum_sq)
            logits = lin_out + inter_out
            probs = sigmoid(logits)

            # Gradients (logistic loss)
            grad = (probs - yb).astype(np.float32)          # (B,)

            # Bias gradient
            g_bias = np.mean(grad)

            # Linear gradients
            g_lin = np.zeros_like(linear)
            np.add.at(g_lin, xb.ravel(), grad.repeat(d))

            # Interaction gradients
            g_int = np.zeros_like(inter)
            # For each sample, each feature: grad * (sum_v - v_i)
            # We can compute per sample and accumulate.
            for b in range(B):
                gb = grad[b]
                sum_v_b = sum_v[b]          # (K,)
                for j in range(d):
                    idx_flat = xb[b, j]
                    v_ij = v[b, j]          # (K,)
                    g_int[idx_flat] += gb * (sum_v_b - v_ij)

            # Add L2 regularization
            g_bias += L2 * bias
            g_lin += L2 * linear
            g_int += L2 * inter

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # inter
            m_int = beta1 * m_int + (1 - beta1) * g_int
            v_int = beta2 * v_int + (1 - beta2) * g_int * g_int
            m_hat = m_int / (1 - beta1 ** t)
            v_hat = v_int / (1 - beta2 ** t)
            inter -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    out = struct.pack("<4i", 0x464D2D31, d, K, 1)  # magic, d, K, C=1 (binary)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += inter.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D2D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 1 || K < 1 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *inter = linear + (size_t)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_sum = bias;
        for (int j = 0; j < K; j++) sum_v[j] = 0.0f;
        float sum_sq = 0.0f;

        for (int j = 0; j < d; j++) {
            int idx = xi[j];
            lin_sum += linear[(size_t)j * 256 + idx];
            const float *v = inter + ((size_t)j * 256 + idx) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = v[kk];
                sum_v[kk] += val;
                sum_sq += val * val;
            }
        }

        float sq_sum_v = 0.0f;
        for (int kk = 0; kk < K; kk++) sq_sum_v += sum_v[kk] * sum_v[kk];
        float inter_out = 0.5f * (sq_sum_v - sum_sq);
        float logit = lin_sum + inter_out;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```