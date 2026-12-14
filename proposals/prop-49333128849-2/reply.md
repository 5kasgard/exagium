```hypothesis
Factorization Machine (FM) with binary output: models all pairwise feature interactions via low-rank factorization (k=8), capturing non-linearities that linear models miss while staying extremely fast. The Adult dataset has known feature interactions (e.g., education×occupation, marital×sex) that FM exploits. We treat all 14 features as 256-value categorical (ordinal bins + categories), use Adam with L2, and output a single logit (sigmoid >0.5 → class 1). Expect >0.855 accuracy at <1000 Ir/item. If accuracy ≤0.8524 or Ir/item ≥1500, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks: binary FM with k factors.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights: magic 0x464D4231, d, k, C=2; float32 w0, w[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    assert C == 2, "FM binary expects 2 classes"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # w0: scalar, w: (d, 256), V: (d, 256, K)
    w0 = np.float32(0.0)
    w = (rng.uniform(-0.01, 0.01, (d, 256)) * math.sqrt(1.0 / 256)).astype(np.float32)
    V = (rng.uniform(-0.01, 0.01, (d, 256, K)) * math.sqrt(1.0 / K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]          # (B, d)
            yi = y[idx]          # (B,)
            B = len(yi)

            # Linear term: w0 + sum_j w[j, xi_j]
            lin = w0 + w[np.arange(d), xi.T].sum(axis=0)          # (B,)

            # Factorization term: 0.5 * sum_f ( (sum_j V[j,xi_j,f])^2 - sum_j V[j,xi_j,f]^2 )
            V_xi = V[np.arange(d), xi.T]                          # (d, B, K)
            sum_V = V_xi.sum(axis=0)                              # (B, K)
            sum_sq_V = (V_xi * V_xi).sum(axis=0)                  # (B, K)
            inter = 0.5 * ((sum_V * sum_V - sum_sq_V).sum(axis=1)) # (B,)

            logit = lin + inter                                   # (B,)
            # Sigmoid + BCE gradient
            p = 1.0 / (1.0 + np.exp(-logit))                      # (B,)
            grad = (p - yi).astype(np.float32)                    # (B,)  dL/dlogit

            # Gradients
            g_w0 = grad.mean() + L2 * w0
            g_w = np.zeros_like(w)
            g_V = np.zeros_like(V)

            # Vectorized accumulation
            for j in range(d):
                vals = xi[:, j]                                   # (B,)
                # w gradient
                np.add.at(g_w[j], vals, grad) / B
                g_w[j] += L2 * w[j]
                # V gradient: (sum_V[f] - V[j,v,f]) * grad
                # For each sample, for each factor: grad[b] * (sum_V[b,f] - V[j,vals[b],f])
                # Accumulate per (j, v, f)
                diff = sum_V - V[j, vals]                         # (B, K)
                # grad[b] * diff[b,f] -> add to g_V[j, vals[b], f]
                # Use loop over factors for clarity (K=8 small)
                for f in range(K):
                    np.add.at(g_V[j, :, f], vals, grad * diff[:, f]) / B
                g_V[j] += L2 * V[j]

            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Pack weights: magic, d, K, C; w0; w[d][256]; V[d][256][K]
    out = struct.pack("<4i", 0x464D4231, d, K, C)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine binary inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0/1).
 * Weights: magic 0x464D4231, d, K, C=2; float32 w0, w[d][256], V[d][256][K]. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D4231) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 16);
    float w0 = p[0];
    const float *w = p + 1;                          // [d][256]
    const float *V = w + (long)d * 256;              // [d][256][K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_sq_V = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear term
        float logit = w0;
        for (int j = 0; j < d; j++) logit += w[(long)j * 256 + xi[j]];

        // Factorization term
        for (int f = 0; f < K; f++) { sum_V[f] = 0.0f; sum_sq_V[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float vf = v[f];
                sum_V[f] += vf;
                sum_sq_V[f] += vf * vf;
            }
        }
        for (int f = 0; f < K; f++) logit += 0.5f * (sum_V[f] * sum_V[f] - sum_sq_V[f]);

        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```