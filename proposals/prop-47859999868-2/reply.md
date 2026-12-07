```hypothesis
Family: label-fm (Factorization Machine). Adult has 14 mixed-type features already quantized to 256 bins each; FM captures all pairwise interactions with O(d*k) parameters (d=14, k=8 → ~130 KB weights) and O(d*k) inference. It should beat label-linear (no interactions) and label-mlp16 (overparameterized) on accuracy/cost. Failure: dev accuracy ≤ 0.8524 or Ir/item > 2000.
```
```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
FM with one-hot per (feature, value): bias + linear + pairwise interactions via k-dim embeddings.
Adam lr 0.03, L2 1e-3, batch 256, epochs min(50, ceil(500000/n)). Deterministic seed 1."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.03, 1e-3, 256, 500000, 50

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
    n, d = X.shape
    C = card["classes"]
    assert C == 2, "FM binary only"
    rng = np.random.default_rng(SEED)

    # Parameters: bias, w[d, 256], V[d, 256, K]
    bias = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias = v_bias = np.float32(0.0)
    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]  # (B, d)
            yb = y[idx]  # (B,)
            B = len(yb)

            # Forward
            linear = np.zeros(B, dtype=np.float32)
            sum_f = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                linear += w[j, xb[:, j]]
                sum_f += V[j, xb[:, j]]
            sum_sq_f = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                v = V[j, xb[:, j]]
                sum_sq_f += v * v
            interaction = 0.5 * np.sum(sum_f * sum_f - sum_sq_f, axis=1)

            scores = bias + linear + interaction
            p = 1.0 / (1.0 + np.exp(-scores))
            g = (p - yb).astype(np.float32)  # (B,)

            # Gradients
            g_bias = g.mean()
            grad_w = np.zeros_like(w)
            grad_V = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(grad_w[j], vals, g)
                v_j_batch = V[j, vals]  # (B, K)
                diff = sum_f - v_j_batch
                for f in range(K):
                    np.add.at(grad_V[j, :, f], vals, g * diff[:, f])
            grad_w /= B
            grad_V /= B

            # Adam updates
            t += 1
            # bias
            g_bias_reg = g_bias + 2 * L2 * bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias_reg
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias_reg * g_bias_reg
            bias -= LR * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)
            # w
            gw_reg = grad_w + 2 * L2 * w
            m_w = beta1 * m_w + (1 - beta1) * gw_reg
            v_w = beta2 * v_w + (1 - beta2) * gw_reg * gw_reg
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # V
            gV_reg = grad_V + 2 * L2 * V
            m_V = beta1 * m_V + (1 - beta1) * gV_reg
            v_V = beta2 * v_V + (1 - beta2) * gV_reg * gV_reg
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Save weights: magic, d, K, C, bias, then per feature: w[256], V[256][K]
    magic = 0x464D31  # "FM1"
    out = struct.pack("<4if", magic, d, K, C, bias)
    for j in range(d):
        out += w[j].astype("<f4").tobytes()
        out += V[j].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record (one per feature, value 0-255). Output: class 0 or 1.
 * Weights: magic 0x464D31, d, K, C, bias, then per feature: w[256], V[256][K] (float32). */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float bias = *ptr++;
    long expected = 20L + (long)d * 256 * (1 + K) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *w = ptr;
    float *V = (float *)(w + (long)d * 256);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_f = malloc(sizeof(float) * K);
    float *sum_sq_f = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = 0.0f;
        for (int f = 0; f < K; f++) { sum_f[f] = 0.0f; sum_sq_f[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            linear += w[(long)j * 256 + v];
            float *Vjv = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = Vjv[f];
                sum_f[f] += val;
                sum_sq_f[f] += val * val;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            float sf = sum_f[f];
            interaction += sf * sf - sum_sq_f[f];
        }
        interaction *= 0.5f;

        float score = bias + linear + interaction;
        float p = 1.0f / (1.0f + expf(-score));
        unsigned char pred = (p > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```