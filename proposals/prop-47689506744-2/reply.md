```hypothesis
Factorization Machine (FM) with embedding dimension k=8 captures all pairwise feature interactions via low-rank dot products, ideal for tabular data where interactions (e.g., education×occupation) matter. It adds only O(d*k) params vs O(d^2) for full interactions. At inference: O(d*k) FLOPs (d=14, k=8) — ~2× linear cost, far below MLP. Expect dev accuracy > 0.855 (beating linear's 0.8524) at < 1500 Ir/item. Fails if accuracy ≤ 0.853 or cost > 2000 Ir/item.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via k-dim embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Exports: magic 0x464D31, d, k; float32 bias, linear[d][256], latent[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 400000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters: bias (1), linear[d][256], latent[d][256][K]
    bias = np.float32(0.0)
    linear = rng.uniform(-0.01, 0.01, (d, 256)).astype(np.float32)
    latent = rng.uniform(-0.01, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_lat, v_lat = np.zeros_like(latent), np.zeros_like(latent)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward
            lin_sum = bias + np.sum(linear[np.arange(d)[:, None], xb.T], axis=0)  # (bsz,)
            lat_sum = np.sum(latent[np.arange(d)[:, None], xb.T], axis=0)         # (bsz, K)
            lat_sq_sum = np.sum(latent[np.arange(d)[:, None], xb.T] ** 2, axis=0) # (bsz, K)
            inter = 0.5 * np.sum(lat_sum ** 2 - lat_sq_sum, axis=1)               # (bsz,)
            logits = lin_sum + inter                                              # (bsz,)
            probs = sigmoid(logits)

            # Gradients (logistic loss)
            grad_logit = (probs - yb).astype(np.float32)  # (bsz,)

            # Bias gradient
            g_bias = grad_logit.mean()

            # Linear gradients: for each feature j, each value v, average grad_logit over samples where xb[:,j]==v
            g_lin = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        g_lin[j, v] = grad_logit[mask].mean()

            # Latent gradients: dL/dV_{j,v,k} = grad_logit * (lat_sum_k - V_{j,v,k})
            # For each sample i: lat_sum[i] = sum_j V_{j, xb[i,j]}
            # So d(inter)/dV_{j,v,k} = 1_{xb[i,j]==v} * (lat_sum[i,k] - V_{j,v,k})
            g_lat = np.zeros_like(latent)
            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        # (n_mask, K)
                        diff = lat_sum[mask] - latent[j, v]  # broadcasting
                        g_lat[j, v] = np.mean(grad_logit[mask][:, None] * diff, axis=0)

            # L2 regularization
            g_lin += L2 * linear
            g_lat += L2 * latent

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            # Bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # Linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            linear -= LR * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)

            # Latent
            m_lat = beta1 * m_lat + (1 - beta1) * g_lat
            v_lat = beta2 * v_lat + (1 - beta2) * g_lat * g_lat
            latent -= LR * (m_lat / (1 - beta1 ** t)) / (np.sqrt(v_lat / (1 - beta2 ** t)) + eps)

    # Pack weights: magic, d, k, bias, linear[d][256], latent[d][256][k]
    out = struct.pack("<3i", 0x464D31, d, K)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += latent.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0/1). FM with k-dim embeddings.
 * Weights: magic 0x464D31, int32 d, int32 k, float bias, float linear[d][256], float latent[d][256][k]. */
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
    if (nw < 12 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2];
    if (d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 3);
    float bias = *p++;                          // bias
    const float *linear = p; p += d * 256;      // linear[d][256]
    const float *latent = p;                    // latent[d][256][K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lat_sum = malloc(sizeof(float) * K);
    float *lat_sq_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_sum = bias;
        for (int kk = 0; kk < K; kk++) { lat_sum[kk] = 0.0f; lat_sq_sum[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            lin_sum += linear[(long)j * 256 + v];
            const float *lv = latent + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float w = lv[kk];
                lat_sum[kk] += w;
                lat_sq_sum[kk] += w * w;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float t = lat_sum[kk];
            inter += 0.5f * (t * t - lat_sq_sum[kk]);
        }
        float score = lin_sum + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```