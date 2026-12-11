```hypothesis
Family: Factorization Machine (FM) with k=8 factors, same per-column encoding as label-linear (z-scored ordinal, one-hot categorical). Why: FM models all pairwise interactions via low-rank factorization, critical for categorical tabular data (e.g., education×occupation), adding only D*k≈800 params vs D^2. Inference uses precomputed per-byte lookup tables: 14 columns × (1 linear + 8 factor) contributions, then 0.5*Σ_f(sum_f² - sum_sq_f) – cost similar to label-linear but with interaction power. Failure: dev accuracy ≤0.8524 (label-linear) or Ir/item >1500.
```
```python
"""Factorization Machine for tabular label tasks: fixed-size byte items, deterministic training.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding per card: ordinal z-scored, categorical one-hot over training values.
FM: logit = w0 + Σ w_i x_i + 0.5 Σ_f[(Σ_i v_{if} x_i)² - Σ_i v_{if}² x_i²].
Adam lr=1e-2, L2=1e-4, minibatch=64, epochs=min(100, ceil(600000/n)).
Exported as per-byte lookup tables: magic 0x464D3130, d, k, C; float32 bias, then d×256×(1+k) floats."""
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
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Build per-column encoding matrices (256 x D_j)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E)

    # Concatenate to full feature matrix Z (n x D)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, D = Z.shape

    # Initialize FM parameters
    scale = math.sqrt(6.0 / D)
    w = (rng.uniform(-1, 1, D) * scale).astype(np.float32)
    V = (rng.uniform(-1, 1, (D, K)) * scale).astype(np.float32)
    w0 = np.float32(0.0)

    # Adam state
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bsz = len(yy)

            # Forward
            linear = z @ w + w0
            s_mat = z @ V
            q_mat = (z * z) @ (V * V)
            fm = 0.5 * np.sum(s_mat * s_mat - q_mat, axis=1)
            logit = linear + fm
            p = 1.0 / (1.0 + np.exp(-logit))
            g_logit = (p - yy).astype(np.float32)

            # Gradients
            g_w0 = g_logit.mean()
            g_w = (z.T @ g_logit) / bsz + L2 * w
            term1 = (g_logit[:, None] * s_mat).T @ z
            term2 = V * (g_logit @ (z * z))[:, None]
            g_V = (term1.T - term2) / bsz + L2 * V

            # Adam updates
            t += 1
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

    # Build per-byte lookup tables
    linear_tables = []
    factor_tables = []
    off = 0
    for E in enc:
        Dj = E.shape[1]
        w_j = w[off:off + Dj]
        V_j = V[off:off + Dj, :]
        linear_tables.append(E @ w_j)
        factor_tables.append(E @ V_j)
        off += Dj

    # Export
    d = card["input"]["bytes"]
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += np.array([w0], dtype="<f4").tobytes()
    for j in range(d):
        lin = linear_tables[j].astype("<f4")
        fac = factor_tables[j].astype("<f4")
        for v in range(256):
            out += struct.pack("<f", lin[v])
            for f in range(K):
                out += struct.pack("<f", fac[v, f])
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class (0 or 1).
 * Weights format: magic 0x464D3130, d, k, C; float32 bias; then d*256*(1+k) floats:
 *   for each column j, each value v: linear_contrib, factor_contrib[0..k-1]. */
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
    if (C != 2 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expect %ld\n", nw, expected); return 3; }

    const float *data = (const float *)(hd + 4);
    float bias = data[0];
    const float *tables = data + 1;  // d * 256 * (1+K) floats

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_f = malloc(sizeof(float) * K);
    float *sum_sq_f = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear_sum = bias;
        for (int f = 0; f < K; f++) { sum_f[f] = 0.0f; sum_sq_f[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            const float *base = tables + (long)j * 256 * (1 + K) + xi[j] * (1 + K);
            linear_sum += base[0];
            for (int f = 0; f < K; f++) {
                float val = base[1 + f];
                sum_f[f] += val;
                sum_sq_f[f] += val * val;
            }
        }

        float fm_sum = 0.0f;
        for (int f = 0; f < K; f++) {
            float s = sum_f[f];
            fm_sum += 0.5f * (s * s - sum_sq_f[f]);
        }
        float logit = linear_sum + fm_sum;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```