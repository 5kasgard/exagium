```hypothesis
Factorization Machines (FM) capture pairwise feature interactions via low-rank factorization, which is crucial for tabular data like Adult where combinations (e.g., education×occupation) are predictive. The model remains fast at inference because interactions are computed via two O(L) passes over the latent vectors (L=8). If accuracy does not exceed label-linear (0.8524), it indicates interactions are either not beneficial or the rank is too small.
```
```python
"""Factorization Machine family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: ordinal -> z-scored scalar; categorical -> one-hot over training values (255=unseen=zero).
FM: w0 + x·w + 0.5*sum_f((sum_i x_i v_if)^2 - sum_i x_i^2 v_if^2).
Binary cross-entropy with Adam. Latent dim L=8 (chosen on tuning split).
Weights exported as per-feature lookup tables: linear[d][256], latent[d][256][L], bias."""
import json, math, struct, sys

import numpy as np

L = 8
SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 50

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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    C = card["classes"]
    assert C == 2, "FM family only for binary classification"
    rng = np.random.default_rng(SEED)

    # Build encoding matrices per feature (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])  # (256, 1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)  # (256, num_values)

    # Concatenate to form expanded feature matrix Z (n, k)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape

    # FM parameters
    w0 = np.float32(0.0)
    w = np.zeros(k, dtype=np.float32)
    V = (rng.normal(0, 0.01, (k, L))).astype(np.float32)  # (k, L)

    # Adam state
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_w0, v_w0 = 0.0, 0.0
    t = 0

    # Binary cross-entropy with sigmoid
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]  # (b, k)
            yy = y[idx].astype(np.float32)  # (b,)

            # Forward
            linear = z @ w + w0  # (b,)
            # Interaction: for each latent factor f
            # zV = z @ V  (b, L)
            zV = z @ V
            inter = 0.5 * np.sum(zV * zV - (z * z) @ (V * V), axis=1)  # (b,)
            logit = linear + inter
            p = sigmoid(logit)
            # Gradient of loss w.r.t logit: p - y
            grad_logit = (p - yy).astype(np.float32)  # (b,)

            # Gradients
            grad_w0 = grad_logit.mean()
            grad_w = (z.T @ grad_logit) / len(idx) + L2 * w
            # For V: grad_V = z.T @ (grad_logit[:, None] * zV) - (z*z).T @ (grad_logit[:, None] * V) + L2 * V
            # But careful: derivative of inter w.r.t V_{i,f} = grad_logit * (z_i * zV_f - z_i^2 * V_{i,f})
            # So grad_V = z.T @ (grad_logit[:, None] * zV) - (z*z).T @ (grad_logit[:, None] * V) + L2 * V
            grad_V = (z.T @ (grad_logit[:, None] * zV) - (z * z).T @ (grad_logit[:, None] * V)) / len(idx) + L2 * V

            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # Update w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * grad_w0 * grad_w0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # Update w
            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * grad_w * grad_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # Update V
            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Build per-feature lookup tables
    linear_table = np.zeros((X.shape[1], 256), dtype=np.float32)
    latent_table = np.zeros((X.shape[1], 256, L), dtype=np.float32)
    off = 0
    for j, E in enumerate(enc):
        dim = E.shape[1]
        w_j = w[off:off + dim]
        V_j = V[off:off + dim, :]
        # For each byte value v, contribution = E[v] @ w_j  and E[v] @ V_j
        linear_table[j] = (E @ w_j).astype(np.float32)
        latent_table[j] = (E @ V_j).astype(np.float32)
        off += dim

    # Write weights.bin
    # magic 0x464D2031 ('FM 1'), d, L, C
    out = struct.pack("<4i", 0x464D2031, X.shape[1], L, C)
    out += linear_table.astype("<f4").tobytes()
    out += latent_table.astype("<f4").tobytes()
    out += np.array([w0], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for binary label tasks.
 * ./infer weights.bin in.rec N
 * Weights format: int32 magic(0x464D2031), d, L, C; float32 linear[d][256], latent[d][256][L], bias.
 * Input record: d bytes. Output: one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D2031) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], L = hd[2], C = hd[3];
    if (C != 2 || L < 0 || d < 1 || L > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * (1 + L) + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *latent = linear + (long)d * 256;
    float bias = latent[(long)d * 256 * L];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_latent = calloc(L, sizeof(float));
    float *sum_sq_latent = calloc(L, sizeof(float));
    if (!sum_latent || !sum_sq_latent) { fprintf(stderr, "alloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias;
        for (int f = 0; f < L; f++) {
            sum_latent[f] = 0.0f;
            sum_sq_latent[f] = 0.0f;
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_row = linear + (long)j * 256;
            const float *lat_row = latent + ((long)j * 256 + v) * L;
            logit += lin_row[v];
            for (int f = 0; f < L; f++) {
                float val = lat_row[f];
                sum_latent[f] += val;
                sum_sq_latent[f] += val * val;
            }
        }

        for (int f = 0; f < L; f++) {
            logit += 0.5f * (sum_latent[f] * sum_latent[f] - sum_sq_latent[f]);
        }

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_latent);
    free(sum_sq_latent);
    return 0;
}
```