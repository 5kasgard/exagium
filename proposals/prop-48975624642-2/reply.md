```hypothesis
Factorization Machine (FM) with 8 factors captures pairwise feature interactions efficiently, which should improve over linear regression on this tabular dataset with mixed ordinal/categorical features. The model remains lightweight: ~14*256*(1+8) ≈ 32k parameters, inference cost similar to a tiny MLP. If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-mlp16 (2325 Ir/item), the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports per-byte lookup tables: magic 0x464D31, d, k, C=2, float32 bias,
then for each feature j (0..d-1) and byte value v (0..255):
  float32 linear_contrib, float32 factor_contrib[k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # Build encoding matrices per feature (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])  # (256,1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)  # (256, n_cat)
    # Expanded feature matrix Z
    Z_list = [E[X[:, j]] for j, E in enumerate(enc)]
    Z = np.concatenate(Z_list, axis=1).astype(np.float32)
    n, D = Z.shape

    # FM parameters: w0, w (D), V (D, K)
    w0 = 0.0
    w = np.zeros(D, dtype=np.float32)
    V = (rng.normal(0, 0.01, (D, K))).astype(np.float32)

    # Adam state
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_w0, v_w0 = 0.0, 0.0
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bsz = len(yy)

            # FM forward: logit = w0 + z·w + 0.5*( (z·V)^2 - z·(V^2) )
            zV = z @ V  # (bsz, K)
            zV2 = z @ (V * V)  # (bsz, K)
            inter = 0.5 * np.sum(zV * zV - zV2, axis=1)
            logits = w0 + z @ w + inter

            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = p - yy  # (bsz,)

            # Gradients
            g_w0 = grad.mean()
            g_w = (z.T @ grad) / bsz + L2 * w
            # d(inter)/dV = z.T @ (grad[:,None] * (zV - V))  (since d/dV 0.5*( (zV)^2 - zV2 ) = z.T @ (zV - V) per sample)
            # Actually: inter = 0.5 * sum_k ( (sum_i z_i V_ik)^2 - sum_i z_i V_ik^2 )
            # d inter / d V_ik = grad * ( z_i * (sum_j z_j V_jk) - z_i V_ik ) = grad * z_i * (zV_k - V_ik)
            # So for each sample: grad * z_i * (zV - V_i)
            # Vectorized: (z.T @ (grad[:,None] * zV)) - (z.T @ (grad[:,None] * V))? Wait, V is (D,K), z is (bsz,D)
            # For each feature i, we need sum over samples: grad * z_i * (zV - V_i)
            # Let's compute: g_V = (z.T @ (grad[:,None] * zV)) - ( (z * grad[:,None]).T @ V )
            # But simpler: g_V = z.T @ (grad[:,None] * (zV - V[None,:,:]))? No, V is per feature.
            # We'll do loop over K for clarity (K=8 small).
            g_V = np.zeros_like(V)
            for k in range(K):
                # d inter_k / d V_ik = grad * z_i * (zV_k - V_ik)
                g_V[:, k] = (z * grad[:, None]).T @ (zV[:, k] - V[:, k]) / bsz
            g_V += L2 * V

            t += 1
            # Adam updates
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (math.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Export per-byte lookup tables
    # For each feature j, byte v: linear_contrib = sum_i w[off+i] * E_j[v,i]
    # factor_contrib = sum_i V[off+i] * E_j[v,i]  (vector K)
    out = bytearray()
    out += struct.pack("<4i", 0x464D31, d, K, C)
    out += struct.pack("<f", w0)
    off = 0
    for j, E in enumerate(enc):
        dim = E.shape[1]
        w_j = w[off:off + dim]
        V_j = V[off:off + dim]
        # E is (256, dim), w_j (dim), V_j (dim, K)
        # linear_contrib: (256,) = E @ w_j
        # factor_contrib: (256, K) = E @ V_j
        lin = E @ w_j
        fac = E @ V_j
        for v in range(256):
            out += struct.pack("<f", lin[v])
            out += struct.pack(f"<{K}f", *fac[v])
        off += dim
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output: 1 byte class (0/1).
 * Weights format: magic 0x464D31, int32 d, int32 k, int32 C(=2),
 * float32 bias, then for each feature j (0..d-1) and byte v (0..255):
 *   float32 linear_contrib, float32 factor_contrib[k]. */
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
    if (hd[0] != 0x464D31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K <= 0 || K > 64 || C != 2) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (1L + (long)d * 256 * (1L + K));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *ptr = (const float *)(wb + 16);
    float bias = *ptr++;
    // Allocate lookup tables: linear[d][256], factor[d][256][K]
    float *linear = malloc(sizeof(float) * d * 256);
    float *factor = malloc(sizeof(float) * d * 256 * K);
    for (int j = 0; j < d; j++) {
        for (int v = 0; v < 256; v++) {
            linear[j * 256 + v] = *ptr++;
            for (int k = 0; k < K; k++) factor[(j * 256 + v) * K + k] = *ptr++;
        }
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float sum_lin = bias;
        float sum_fac[64] = {0};
        float sum_fac_sq[64] = {0};
        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            sum_lin += linear[idx];
            const float *fac = factor + idx * K;
            for (int u = 0; u < K; u++) {
                sum_fac[u] += fac[u];
                sum_fac_sq[u] += fac[u] * fac[u];
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < K; u++) inter += sum_fac[u] * sum_fac[u] - sum_fac_sq[u];
        inter *= 0.5f;
        float logit = sum_lin + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```