```hypothesis
We propose a Factorization Machine (FM) with 8-dimensional embeddings per feature value. FMs capture pairwise feature interactions efficiently, which are crucial for tabular data like Adult, while remaining lightweight. The model uses raw byte indices (0-255) for all 14 columns, a single bias, linear weights, and embeddings. Trained with Adam (lr=0.01, L2=1e-4) for 50 epochs, it should beat label-linear (0.8524) on dev accuracy. If dev accuracy ≤ 0.8524, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: int32 magic=0x464D3130, d, k, 0; float32 bias, linear[d*256], emb[d*256*k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
K = 8                # embedding dimension
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "Binary classification only"

    # Load data: each record is exactly d bytes
    X_bytes = b"".join(records(sys.argv[2]))
    n = len(X_bytes) // d
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    rng = np.random.default_rng(SEED)

    # Parameters
    bias = np.float32(0.0)
    linear = np.zeros(d * 256, dtype=np.float32)
    emb = (rng.normal(0, 0.01, size=(d * 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Linear part
            lin_idx = (np.arange(d) * 256 + xb.T).T  # (B, d)
            lin_part = np.sum(linear[lin_idx], axis=1)  # (B,)

            # Embedding part
            emb_batch = emb[lin_idx]  # (B, d, K)
            sum_emb = np.sum(emb_batch, axis=1)        # (B, K)
            sum_emb_sq = np.sum(emb_batch ** 2, axis=1) # (B, K)
            inter = 0.5 * np.sum(sum_emb ** 2 - sum_emb_sq, axis=1)  # (B,)

            logits = bias + lin_part + inter
            probs = 1.0 / (1.0 + np.exp(-logits))
            grad = probs - yb  # (B,)

            # Gradients
            dbias = np.mean(grad).astype(np.float32)

            dlinear = np.zeros_like(linear)
            for j in range(d):
                np.add.at(dlinear, lin_idx[:, j], grad / B)

            demb = np.zeros_like(emb)
            # demb for each feature: (sum_emb - emb_ij) * grad_i
            # sum_emb shape (B,K), emb_batch (B,d,K), grad (B,)
            # broadcast: (sum_emb[:, None, :] - emb_batch) * grad[:, None, None]
            diff = (sum_emb[:, None, :] - emb_batch) * grad[:, None, None]  # (B, d, K)
            for j in range(d):
                np.add.at(demb, lin_idx[:, j], diff[:, j, :] / B)

            # L2 regularization
            dlinear += L2 * linear
            demb += L2 * emb

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * dbias
            v_bias = beta2 * v_bias + (1 - beta2) * (dbias * dbias)
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * dlinear
            v_lin = beta2 * v_lin + (1 - beta2) * (dlinear * dlinear)
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * demb
            v_emb = beta2 * v_emb + (1 - beta2) * (demb * demb)
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            emb -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x464D3130  # "FM10"
    header = struct.pack("<4i", magic, d, K, 0)
    payload = struct.pack("<f", bias) + linear.astype("<f4").tobytes() + emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + payload)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2];
    if (d != 14 || K != 8) { fprintf(stderr, "unexpected d=%d K=%d\n", d, K); return 3; }
    long expected_floats = 1L + (long)d * 256 + (long)d * 256 * K;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *params = (const float *)(hd + 4);
    float bias = params[0];
    const float *linear = params + 1;
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_emb[8], sum_emb_sq[8];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = bias;
        for (int f = 0; f < K; f++) { sum_emb[f] = 0.0f; sum_emb_sq[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            score += linear[idx];
            const float *e = emb + (long)idx * K;
            for (int f = 0; f < K; f++) {
                float v = e[f];
                sum_emb[f] += v;
                sum_emb_sq[f] += v * v;
            }
        }
        for (int f = 0; f < K; f++) score += 0.5f * (sum_emb[f] * sum_emb[f] - sum_emb_sq[f]);
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```