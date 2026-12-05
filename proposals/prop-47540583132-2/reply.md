```hypothesis
Family: label-fm (Factorization Machine with k=4 latent dimensions per feature value).
Why: Adult income prediction benefits from pairwise feature interactions (e.g., education × occupation, marital-status × relationship). An FM models all pairwise interactions via low-rank factorization, adding only O(k·d·256) parameters (k=4, d=14 → ~18K params) vs. MLP's O(d·256·H). Inference computes linear term + 0.5·((Σv)² - Σv²) in O(k·d) ≈ 60 FLOPs, comparable to linear but more expressive.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 1000.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: each of the 14 columns is a categorical feature with 256 values (0-255).
Model: score = w0 + sum_j w[j][x_j] + sum_f 0.5 * ((sum_j v_f[j][x_j])^2 - sum_j v_f[j][x_j]^2)
where f=1..k (k=4). Binary logistic loss, Adam optimizer, deterministic seed 1.
Exported: int32 magic 0x464D3130, d, k, C; float32 w0, w[d][256], v[k][d][256]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 400000, 100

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
    rng = np.random.default_rng(SEED)

    # Parameters: w0 (scalar), w[d, 256], v[k, d, 256]
    w0 = np.float32(0.0)
    w = (rng.normal(0, 0.01, (d, 256)) * 0.01).astype(np.float32)
    v = (rng.normal(0, 0.01, (K, d, 256)) * 0.01).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward: compute scores
            # Linear part
            lin = w0 + np.sum(w[np.arange(d), xb.T], axis=0)  # [bsz]
            # FM part
            v_sum = np.sum(v[:, np.arange(d), xb.T], axis=1)   # [k, bsz]
            v_sq_sum = np.sum(v[:, np.arange(d), xb.T] ** 2, axis=1)  # [k, bsz]
            fm = 0.5 * np.sum(v_sum ** 2 - v_sq_sum, axis=0)  # [bsz]
            scores = lin + fm  # [bsz]

            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-scores))
            grad = (p - yb).astype(np.float32)  # [bsz], dL/dscore

            # Backward
            # w0
            g_w0 = float(grad.mean()) + L2 * w0
            # w
            g_w = np.zeros_like(w)
            for j in range(d):
                vals = xb[:, j]
                for val in range(256):
                    mask = (vals == val)
                    if np.any(mask):
                        g_w[j, val] = grad[mask].mean() + L2 * w[j, val]
            # v
            g_v = np.zeros_like(v)
            for f in range(K):
                for j in range(d):
                    vals = xb[:, j]
                    for val in range(256):
                        mask = (vals == val)
                        if np.any(mask):
                            # d(fm)/d(v_f[j,val]) = (v_sum[f] - v_f[j,val]) * grad
                            g_v[f, j, val] = np.mean((v_sum[f, mask] - v[f, j, val]) * grad[mask]) + L2 * v[f, j, val]

            t += 1
            # Adam updates
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (math.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_v = beta1 * m_v + (1 - beta1) * g_v
            v_v = beta2 * v_v + (1 - beta2) * g_v * g_v
            v -= LR * (m_v / (1 - beta1 ** t)) / (np.sqrt(v_v / (1 - beta2 ** t)) + eps)

    # Export weights
    # Format: magic, d, K, C; w0; w[d][256]; v[K][d][256]
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Weights format: int32 magic 0x464D3130, d, K, C; float32 w0, w[d][256], v[K][d][256]. */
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
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)K * d * 256);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    float w0 = *ptr++;
    const float *w = ptr; ptr += (long)d * 256;
    const float *v = ptr;  /* [K][d][256] */

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float v_sum[16], v_sq_sum[16];  /* K <= 16 */

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = w0;
        for (int f = 0; f < K; f++) { v_sum[f] = 0.0f; v_sq_sum[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            score += w[(long)j * 256 + val];
            for (int f = 0; f < K; f++) {
                float vf = v[((long)f * d + j) * 256 + val];
                v_sum[f] += vf;
                v_sq_sum[f] += vf * vf;
            }
        }
        for (int f = 0; f < K; f++) {
            score += 0.5f * (v_sum[f] * v_sum[f] - v_sq_sum[f]);
        }

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```