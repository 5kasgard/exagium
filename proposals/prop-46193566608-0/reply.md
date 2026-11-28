```hypothesis
Family: label-fm (factorization machine with latent dimension 8).
Why: Adult has known feature interactions (e.g., education×occupation, marital×sex). FM captures pairwise interactions with O(k·d) parameters, improving over linear while staying lightweight. The one-hot encoding yields 3584 linear weights; adding 8-d embeddings per feature value (28k params) fits in cache and computes fast.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-mlp16 (≈2300 Ir/item), the model doesn't justify its complexity.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
K = 8
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 20

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2, "Only binary classification supported"
    
    rng = np.random.default_rng(SEED)
    # Initialize parameters
    bias = 0.0
    linear = np.zeros((d, 256), dtype=np.float32)
    embeddings = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)
    
    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_linear = np.zeros_like(linear)
    v_linear = np.zeros_like(linear)
    m_emb = np.zeros_like(embeddings)
    v_emb = np.zeros_like(embeddings)
    
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    n = X.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]  # (B, d)
            yb = y[idx]  # (B,)
            B = xb.shape[0]
            
            # Forward
            logits = np.full(B, bias, dtype=np.float32)
            sum_v = np.zeros((B, K), dtype=np.float32)
            sum_v_sq = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                vals = xb[:, j]
                logits += linear[j, vals]
                emb = embeddings[j, vals]  # (B, K)
                sum_v += emb
                sum_v_sq += emb * emb
            interaction = 0.5 * (np.sum(sum_v * sum_v, axis=1) - np.sum(sum_v_sq, axis=1))
            logits += interaction
            
            # Sigmoid and loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = (p - yb).astype(np.float32)  # dL/dlogit
            
            # Backward
            g_bias = np.mean(grad_logit)
            g_linear = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_linear[j], vals, grad_logit)
            g_linear /= B
            g_linear += L2 * linear
            
            g_emb = np.zeros_like(embeddings)
            for j in range(d):
                vals = xb[:, j]
                emb_j = embeddings[j, vals]  # (B, K)
                factor = grad_logit[:, None] * (sum_v - emb_j)  # (B, K)
                np.add.at(g_emb[j], vals, factor)
            g_emb /= B
            g_emb += L2 * embeddings
            
            # Adam update
            t += 1
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_bias_hat = m_bias / (1 - beta1 ** t)
            v_bias_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_bias_hat / (np.sqrt(v_bias_hat) + eps)
            
            m_linear = beta1 * m_linear + (1 - beta1) * g_linear
            v_linear = beta2 * v_linear + (1 - beta2) * g_linear * g_linear
            m_linear_hat = m_linear / (1 - beta1 ** t)
            v_linear_hat = v_linear / (1 - beta2 ** t)
            linear -= LR * m_linear_hat / (np.sqrt(v_linear_hat) + eps)
            
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            m_emb_hat = m_emb / (1 - beta1 ** t)
            v_emb_hat = v_emb / (1 - beta2 ** t)
            embeddings -= LR * m_emb_hat / (np.sqrt(v_emb_hat) + eps)
    
    # Write weights.bin
    magic = 0x464D4C31  # "FML1"
    # Format: magic (int32), d (int32), K (int32), C (int32), bias (float32), linear (d*256 float32), embeddings (d*256*K float32)
    header = struct.pack("<4i f", magic, d, K, C, bias)
    linear_bytes = linear.astype("<f4").tobytes()
    emb_bytes = embeddings.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + linear_bytes + emb_bytes)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K <= 0 || K > 64) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 20 + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *bias_ptr = (float *)(hd + 4);
    float bias = *bias_ptr;
    float *linear = bias_ptr + 1;
    float *emb = linear + d * 256;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(K * sizeof(float));
    float *sum_v_sq = malloc(K * sizeof(float));
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float logit = bias;
        for (int l = 0; l < K; l++) { sum_v[l] = 0.0f; sum_v_sq[l] = 0.0f; }
        for (int j = 0; j < d; j++) {
            uint8_t val = xi[j];
            logit += linear[j * 256 + val];
            float *e = emb + (j * 256 + val) * K;
            for (int l = 0; l < K; l++) {
                float v = e[l];
                sum_v[l] += v;
                sum_v_sq[l] += v * v;
            }
        }
        for (int l = 0; l < K; l++) {
            logit += 0.5f * (sum_v[l] * sum_v[l] - sum_v_sq[l]);
        }
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_v);
    free(sum_v_sq);
    free(wb);
    if (x) free(x);
    return 0;
}
```