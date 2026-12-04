```hypothesis
Factorization Machines (label-fm) capture pairwise feature interactions via low-rank embeddings, crucial for tabular data like Adult where combinations (e.g., education×occupation) are predictive. They are more expressive than linear models but cheaper than GBDTs or deep MLPs. We target dev accuracy >0.855 (beating label-linear's 0.8524) with inference cost between linear and MLP16. Failure if dev accuracy ≤0.8524 or Ir/item >3000.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Model: bias + linear weights per feature value + pairwise interactions via embeddings (dim K).
Exported as: uint32 magic 0x464D3132, int32 d, K, C; float32 bias, W[d*256], V[d*256*K]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 8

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
    assert C == 2
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters: bias, W[d,256], V[d,256,K]
    bias = np.float32(0.0)
    W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    num_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(num_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            linear = bias + np.sum(W[np.arange(d), xb.T], axis=0)  # (B,)
            sum_v = np.zeros((B, K), dtype=np.float32)
            sum_v2 = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                v = V[j, xb[:, j], :]      # (B, K)
                sum_v += v
                sum_v2 += v * v
            interaction = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
            logit = linear + interaction

            # Loss gradient (BCE)
            prob = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (prob - yb) / B    # (B,)

            # Gradients
            grad_bias = np.sum(grad_logit)
            grad_W = np.zeros_like(W)
            grad_V = np.zeros_like(V)

            for j in range(d):
                vals = xb[:, j]                 # (B,)
                # linear part
                np.add.at(grad_W[j], vals, grad_logit)
                # interaction part
                v = V[j, vals, :]               # (B, K)
                term = grad_logit[:, None] * (sum_v - v)  # (B, K)
                np.add.at(grad_V[j], vals, term)

            # L2 regularization
            grad_W += L2 * W
            grad_V += L2 * V
            grad_bias += L2 * bias  # bias regularization optional

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * grad_bias
            v_bias = beta2 * v_bias + (1 - beta2) * grad_bias * grad_bias
            m_bias_hat = m_bias / (1 - beta1 ** t)
            v_bias_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_bias_hat / (np.sqrt(v_bias_hat) + eps)

            # W
            m_W = beta1 * m_W + (1 - beta1) * grad_W
            v_W = beta2 * v_W + (1 - beta2) * grad_W * grad_W
            m_W_hat = m_W / (1 - beta1 ** t)
            v_W_hat = v_W / (1 - beta2 ** t)
            W -= LR * m_W_hat / (np.sqrt(v_W_hat) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

    # Write weights
    magic = 0x464D3132  # "FM12"
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += struct.pack("<f", bias)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (feature values 0..255). Output: one byte class (0 or 1). */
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
    unsigned char *wdata = slurp(argv[1], &nw);
    uint32_t *hdr = (uint32_t *)wdata;
    if (nw < 16 || hdr[0] != 0x464D3132) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hdr[1], K = (int)hdr[2], C = (int)hdr[3];
    if (d != 14 || K != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    float *ptr = (float *)(hdr + 4);
    float bias = ptr[0];
    float *W = ptr + 1;
    float *V = W + d * 256;
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = bias;
        for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_v2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            linear += W[j * 256 + val];
            const float *v = V + (j * 256 + val) * K;
            for (int f = 0; f < K; f++) {
                float vf = v[f];
                sum_v[f] += vf;
                sum_v2[f] += vf * vf;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            interaction += 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);
        }
        float logit = linear + interaction;
        unsigned char best = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```