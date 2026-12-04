```hypothesis
Family: label-fm (Factorization Machine). 
Why: Adult has 14 mixed ordinal/categorical features; FM captures pairwise interactions via low-rank embeddings, known to excel on tabular data with categorical features. It should beat linear (0.8524) and approach MLP/GBDT with lower inference cost (O(d·K) per item, K=8). 
Failure: If dev accuracy ≤ 0.8524 or inference cost exceeds label-linear significantly.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x464D3130, d, K, C; float32 arrays: bias0[C], bias[d][256][C], latent[d][256][K][C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
K = 8
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50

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
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    bias0 = np.zeros(C, dtype=np.float32)
    bias = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    latent = rng.normal(0, 0.01, (d, 256, K, C)).astype(np.float32)

    # Adam state
    m_bias0, v_bias0 = np.zeros_like(bias0), np.zeros_like(bias0)
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_latent, v_latent = np.zeros_like(latent), np.zeros_like(latent)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def compute_logits(X_batch):
        """X_batch: (b, d) uint8 -> logits (b, C) float32"""
        b = X_batch.shape[0]
        logits = np.zeros((b, C), dtype=np.float32)
        for c in range(C):
            logits[:, c] = bias0[c]
        # Linear part
        for j in range(d):
            idx = X_batch[:, j]
            logits += bias[j, idx, :]
        # Interaction part
        for c in range(C):
            sum_v = np.zeros((b, K), dtype=np.float32)
            sum_sq_v = np.zeros((b, K), dtype=np.float32)
            for j in range(d):
                idx = X_batch[:, j]
                v = latent[j, idx, :, c]  # (b, K)
                sum_v += v
                sum_sq_v += v * v
            inter = 0.5 * (np.sum(sum_v * sum_v, axis=1) - np.sum(sum_sq_v, axis=1))
            logits[:, c] += inter
        return logits

    def softmax_cross_entropy(logits, y_batch):
        """logits (b, C), y_batch (b,) -> loss, grad_logits (b, C)"""
        b = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(b), y_batch] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(b), y_batch] -= 1.0
        grad /= b
        return loss, grad.astype(np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits = compute_logits(Xb)
            loss, grad_logits = softmax_cross_entropy(logits, yb)

            # Gradients
            g_bias0 = grad_logits.sum(axis=0)
            g_bias = np.zeros_like(bias)
            g_latent = np.zeros_like(latent)

            for c in range(C):
                g_bias[:, :, c] = np.zeros((d, 256), dtype=np.float32)
                for j in range(d):
                    idx_j = Xb[:, j]
                    # Linear bias gradient
                    np.add.at(g_bias[j, :, c], idx_j, grad_logits[:, c])
                # Interaction gradients
                # For each example, dL/dv = grad_logits * (sum_v - v)
                sum_v = np.zeros((len(yb), K), dtype=np.float32)
                for j in range(d):
                    idx_j = Xb[:, j]
                    v = latent[j, idx_j, :, c]
                    sum_v += v
                for j in range(d):
                    idx_j = Xb[:, j]
                    v = latent[j, idx_j, :, c]
                    # (sum_v - v) * grad_logits[:, c][:, None]
                    gv = (sum_v - v) * grad_logits[:, c, None]
                    np.add.at(g_latent[j, :, :, c], idx_j, gv)

            # L2 regularization gradients
            g_bias += L2 * bias
            g_latent += L2 * latent
            g_bias0 += L2 * bias0

            t += 1
            # Adam updates
            for param, grad, m, v in [
                (bias0, g_bias0, m_bias0, v_bias0),
                (bias, g_bias, m_bias, v_bias),
                (latent, g_latent, m_latent, v_latent)
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x464D3130  # "FM10"
    out = struct.pack("<4i", magic, d, K, C)
    out += bias0.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    out += latent.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (feature indices). Output record: 1 byte (class index 0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x464D3130) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], K = (int)hd[2], C = (int)hd[3];
    if (C != 2 || d <= 0 || K <= 0 || d > 256 || K > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (C + (long)d * 256 * C + (long)d * 256 * K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias0 = (const float *)(wb + 16);
    const float *bias = bias0 + C;
    const float *latent = bias + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v0 = malloc(sizeof(float) * K);
    float *sum_v1 = malloc(sizeof(float) * K);
    float *sq_sum0 = malloc(sizeof(float) * K);
    float *sq_sum1 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit0 = bias0[0], logit1 = bias0[1];
        memset(sum_v0, 0, K * sizeof(float));
        memset(sum_v1, 0, K * sizeof(float));
        memset(sq_sum0, 0, K * sizeof(float));
        memset(sq_sum1, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            int idx = xi[j];
            const float *b = bias + ((long)j * 256 + idx) * C;
            logit0 += b[0];
            logit1 += b[1];
            const float *v0 = latent + (((long)j * 256 + idx) * K * C);
            const float *v1 = v0 + K;
            for (int kk = 0; kk < K; kk++) {
                sum_v0[kk] += v0[kk];
                sum_v1[kk] += v1[kk];
                sq_sum0[kk] += v0[kk] * v0[kk];
                sq_sum1[kk] += v1[kk] * v1[kk];
            }
        }
        float inter0 = 0.0f, inter1 = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            inter0 += sum_v0[kk] * sum_v0[kk] - sq_sum0[kk];
            inter1 += sum_v1[kk] * sum_v1[kk] - sq_sum1[kk];
        }
        logit0 += 0.5f * inter0;
        logit1 += 0.5f * inter1;

        unsigned char best = (logit1 > logit0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```