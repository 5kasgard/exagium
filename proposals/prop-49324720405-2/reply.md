```hypothesis
Factorization Machine (FM) with k=8 latent factors for pairwise feature interactions. The Adult dataset has known feature interactions (e.g., education×occupation, marital-status×relationship) that linear models miss. FMs model all pairwise interactions in O(k·d) time/space, far cheaper than explicit crosses. Training uses the same deterministic Adam loop as label-linear; inference adds only a few vector ops per item. If dev accuracy ≤ 0.853 or Ir/item > 1500, the model does not justify its complexity.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise dot products in k=8 dims.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D3100, d, k, C; float32 bias, W_lin[d][256], W_fac[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, L2_FAC, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # One-hot encode per feature (256 categories each, 255=unseen handled by zero row)
    # We'll keep dense encoding for SGD: X_enc[n, d*256] sparse but small enough (d=14, 3584 cols)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        if t == "ordinal":
            # Keep as single continuous feature (z-scored)
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((v - mu) / sd)[:, None])
        else:
            # Categorical: one-hot over 256 values
            E = np.zeros((X.shape[0], 256), np.float32)
            E[np.arange(X.shape[0]), X[:, j]] = 1.0
            enc.append(E)
    Z = np.concatenate(enc, axis=1).astype(np.float32)  # [n, D] where D = sum(1 or 256)
    n, D = Z.shape

    # FM parameters: bias, linear weights [D], factor weights [D, K]
    bias = np.float32(0.0)
    W_lin = np.zeros(D, np.float32)
    W_fac = (rng.normal(0, 0.01, (D, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_fac, v_fac = np.zeros_like(W_fac), np.zeros_like(W_fac)
    t = 0

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # [b, D]
            yy = y[idx]         # [b]

            # FM forward: bias + z·W_lin + 0.5 * sum_k ((z·W_fac[:,k])^2 - z^2·W_fac[:,k]^2)
            lin = z @ W_lin                      # [b]
            fac_sum = z @ W_fac                  # [b, K]
            fac_sq_sum = (z * z) @ (W_fac * W_fac)  # [b, K]
            inter = 0.5 * np.sum(fac_sum * fac_sum - fac_sq_sum, axis=1)  # [b]
            logits = bias + lin + inter          # [b]

            # Binary cross-entropy gradient
            p = sigmoid(logits)
            grad = (p - yy).astype(np.float32)   # [b]

            # Gradients
            g_bias = grad.mean()
            g_lin = (z.T @ grad) / len(yy) + L2 * W_lin
            # Factor gradient: for each k, (z·W_fac[:,k]) * z - z^2 * W_fac[:,k]
            g_fac = np.zeros_like(W_fac)
            for k in range(K):
                g_fac[:, k] = (fac_sum[:, k:k+1] * z).sum(axis=0) - (z * z) @ W_fac[:, k]
            g_fac = g_fac / len(yy) + L2_FAC * W_fac

            t += 1
            # Adam updates
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= LR * (m_bias / (1 - beta1 ** t)) / (math.sqrt(v_bias / (1 - beta2 ** t)) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            W_lin -= LR * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)
            # factors
            m_fac = beta1 * m_fac + (1 - beta1) * g_fac
            v_fac = beta2 * v_fac + (1 - beta2) * g_fac * g_fac
            W_fac -= LR * (m_fac / (1 - beta1 ** t)) / (np.sqrt(v_fac / (1 - beta2 ** t)) + eps)

    # Export: we need to convert back to per-original-feature lookup tables for fast inference
    # Original features: d columns, each 0-255.
    # For ordinal: single continuous -> we store (value - mu)/sd * W_lin_segment and same for W_fac
    # For categorical: one-hot -> we store W_lin[val] and W_fac[val] for each val in 0..255

    out = struct.pack("<4i", 0x464D3100, d, K, C)  # magic, d, k, C
    out += struct.pack("<f", bias)

    # Linear weights per original feature value: T_lin[d][256]
    T_lin = np.zeros((d, 256), np.float32)
    # Factor weights per original feature value: T_fac[d][256][K]
    T_fac = np.zeros((d, 256, K), np.float32)

    col = 0
    for j, t in enumerate(card["input"]["types"]):
        if t == "ordinal":
            # Reconstruct mu, sd from training data
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            # For each possible byte value 0..255, compute normalized value and multiply by weights
            w_lin = W_lin[col]
            w_fac = W_fac[col]  # [K]
            for val in range(256):
                z_val = (val - mu) / sd
                T_lin[j, val] = z_val * w_lin
                T_fac[j, val] = z_val * w_fac
            col += 1
        else:
            # Categorical: one-hot over 256
            for val in range(256):
                T_lin[j, val] = W_lin[col + val]
                T_fac[j, val] = W_fac[col + val]
            col += 256

    out += T_lin.astype("<f4").tobytes()
    out += T_fac.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class (0 or 1).
 * Weights: magic 0x464D3100, d, K, C; float32 bias, T_lin[d][256], T_fac[d][256][K].
 * Computes: bias + sum_j T_lin[j][x_j] + 0.5 * sum_k (sum_j T_fac[j][x_j][k])^2 - sum_j T_fac[j][x_j][k]^2 */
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3100) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    // Layout: bias (4), T_lin[d*256], T_fac[d*256*K]
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *p = (float *)(wb + 16);
    float bias = *p++;
    float *T_lin = p; p += (long)d * 256;
    float *T_fac = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_fac = calloc(K, sizeof(float));
    float *sum_fac_sq = calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias;
        // Reset accumulators
        for (int kk = 0; kk < K; kk++) {
            sum_fac[kk] = 0.0f;
            sum_fac_sq[kk] = 0.0f;
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            float *lin_ptr = T_lin + (long)j * 256 + v;
            float *fac_ptr = T_fac + ((long)j * 256 + v) * K;
            logit += *lin_ptr;
            for (int kk = 0; kk < K; kk++) {
                float f = fac_ptr[kk];
                sum_fac[kk] += f;
                sum_fac_sq[kk] += f * f;
            }
        }

        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float s = sum_fac[kk];
            inter += 0.5f * (s * s - sum_fac_sq[kk]);
        }
        logit += inter;

        // Binary classification: sigmoid(logit) > 0.5 -> class 1
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(sum_fac);
    free(sum_fac_sq);
    return 0;
}
```