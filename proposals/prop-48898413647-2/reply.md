```hypothesis
We propose a factorization machine (FM) with embedding dimension 8. FMs capture pairwise feature interactions efficiently, which is crucial for tabular data like Adult where interactions (e.g., education × occupation) matter. The model is trained with Adam and L2 regularization on all 14 byte features (treated as categorical). It should beat linear logistic regression (label-linear) by modeling interactions, while remaining fast at inference (O(d·k) operations). If it fails to exceed 0.8524 accuracy or is slower than label-linear, the hypothesis is disproven.
```

```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x464D4C31, d, k, C, w0, linear[d][256], emb[d][256][k] (float32)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
K = 8
SEED = 1
LR = 0.01
L2_LIN = 1e-4
L2_EMB = 1e-4
BATCH = 256
MAX_EPOCHS = 20
SAMPLES = 500000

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
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    d = card["input"]["bytes"]
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)
    n = X.shape[0]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    w0 = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_w0 = v_w0 = np.float32(0.0)
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(emb)
    v_emb = np.zeros_like(emb)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            # Forward
            lin_part = w0 + np.sum(linear[np.arange(d), xb.T], axis=0)  # (bs,)
            emb_vals = emb[np.arange(d), xb.T]  # (d, bs, K)
            sum_emb = np.sum(emb_vals, axis=0)  # (bs, K)
            sum_emb_sq = np.sum(emb_vals**2, axis=0)
            inter = 0.5 * np.sum(sum_emb**2 - sum_emb_sq, axis=1)
            score = lin_part + inter
            prob = sigmoid(score)
            grad_score = (prob - yb).astype(np.float32)  # (bs,)

            # Backward
            # w0
            gw0 = np.mean(grad_score)
            # linear
            glin = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        glin[j, v] = np.mean(grad_score[mask])
            glin += L2_LIN * linear
            # embeddings
            gemb = np.zeros_like(emb)
            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        # S_k - emb_{j,v,k} for each sample
                        diff = sum_emb[mask] - emb[j, v]  # (m, K)
                        gemb[j, v] = np.mean(grad_score[mask, None] * diff, axis=0)
            gemb += L2_EMB * emb

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_hat = m_w0 / (1 - beta1**t)
            v_hat = v_w0 / (1 - beta2**t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * glin
            v_lin = beta2 * v_lin + (1 - beta2) * glin * glin
            m_hat_lin = m_lin / (1 - beta1**t)
            v_hat_lin = v_lin / (1 - beta2**t)
            linear -= LR * m_hat_lin / (np.sqrt(v_hat_lin) + eps)
            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * gemb
            v_emb = beta2 * v_emb + (1 - beta2) * gemb * gemb
            m_hat_emb = m_emb / (1 - beta1**t)
            v_hat_emb = v_emb / (1 - beta2**t)
            emb -= LR * m_hat_emb / (np.sqrt(v_hat_emb) + eps)

    # Pack weights
    magic = 0x464D4C31  # 'FML1'
    header = struct.pack("<4i", magic, d, K, C)
    w0_bytes = np.array([w0], dtype=np.float32).tobytes()
    lin_bytes = linear.astype("<f4").tobytes()
    emb_bytes = emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + w0_bytes + lin_bytes + emb_bytes)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *linear = p + 1;
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = calloc(K, sizeof(float));
    float *sum_emb_sq = calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = w0;
        for (int j = 0; j < d; j++) {
            score += linear[(long)j * 256 + xi[j]];
        }

        memset(sum_emb, 0, K * sizeof(float));
        memset(sum_emb_sq, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) {
                float v = e[kk];
                sum_emb[kk] += v;
                sum_emb_sq[kk] += v * v;
            }
        }
        for (int kk = 0; kk < K; kk++) {
            score += 0.5f * (sum_emb[kk] * sum_emb[kk] - sum_emb_sq[kk]);
        }

        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```