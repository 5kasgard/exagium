```hypothesis
Factorization Machine (FM) with 8 latent factors captures pairwise feature interactions crucial for tabular data (e.g., education×occupation, marital-status×sex) while adding only ~1K parameters over linear. Trained with logistic loss and Adam, it should exceed label-linear's 0.8524 accuracy at similar inference cost (O(d·k) per item). If dev accuracy ≤0.8524 or inference cost >2× label-linear, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks: 2nd-order interactions via low-rank factors.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), stdlib+numpy, single thread. Exports per-byte lookup tables.
Format: magic 0x464D3231, d, k, C, w0; then per feature j: 256×(1+2k) float32 [lin, fac[k], fac_sq[k]]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2_W, L2_V, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 1e-4, 64, 600000, 100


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
    assert C == 2, "FM binary only"
    rng = np.random.default_rng(SEED)

    # Build encoding matrices per feature (same as label-linear)
    enc = []
    dims = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # (256,1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E)
        dims.append(E.shape[1])
    k_total = sum(dims)

    # Model params
    w0 = np.float32(0.0)
    w = np.zeros(k_total, np.float32)
    V = (rng.uniform(-1, 1, (k_total, K)) * math.sqrt(6.0 / k_total)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)

    # Precompute Z matrix for training
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n = Z.shape[0]
    Z2 = Z * Z

    t = 0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]
            z2 = Z2[idx]
            yy = y[idx]
            bsz = len(yy)

            # Forward
            linear = z @ w + w0
            zV = z @ V                      # (bsz, K)
            zV2 = z2 @ (V * V)              # (bsz, K)
            interaction = 0.5 * np.sum(zV * zV - zV2, axis=1)
            score = linear + interaction

            # Logistic loss gradient
            sig = 1.0 / (1.0 + np.exp(-score))
            g = (sig - yy).astype(np.float32)   # (bsz,)

            # Gradients
            gw0 = g.mean()
            gw = (z.T @ g) / bsz + L2_W * w

            gV = np.zeros_like(V)
            for f in range(K):
                zVf = zV[:, f]
                gV[:, f] = (z.T @ (g * zVf)) / bsz - (z2.T @ (g * V[:, f])) / bsz + L2_V * V[:, f]

            t += 1
            # Adam updates
            def adam_step(param, grad, m, v):
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

            w0 -= LR * gw0 / (1 - beta1 ** t) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)  # scalar adam inline
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            adam_step(w, gw, m_w, v_w)
            adam_step(V, gV, m_V, v_V)

    # Build export tables: per feature j, per value v: [lin, fac[K], fac_sq[K]]
    tables = []
    off = 0
    for j, E in enumerate(enc):
        d = dims[j]
        w_j = w[off:off + d]
        V_j = V[off:off + d]
        V2_j = V_j * V_j
        lin_tbl = E @ w_j                    # (256,)
        fac_tbl = E @ V_j                    # (256, K)
        fac_sq_tbl = (E * E) @ V2_j          # (256, K)
        # Interleave: for each v, [lin, fac[0..K-1], fac_sq[0..K-1]]
        tbl = np.empty((256, 1 + 2 * K), np.float32)
        tbl[:, 0] = lin_tbl
        tbl[:, 1:1 + K] = fac_tbl
        tbl[:, 1 + K:] = fac_sq_tbl
        tables.append(tbl)
        off += d

    # Write weights.bin
    magic = 0x464D3231  # "FM21"
    d = card["input"]["bytes"]
    out = struct.pack("<4if", magic, d, K, C, w0)
    for tbl in tables:
        out += tbl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Weights format: magic 0x464D3231, int32 d,k,C, float32 w0,
 *   then d tables of 256*(1+2k) float32 [lin, fac[k], fac_sq[k]]. */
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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D3231) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24);
    int K = (int32_t)(wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24);
    int C = (int32_t)(wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24);
    if (C != 2) { fprintf(stderr, "C!=2\n"); return 3; }
    float w0 = *(float*)(wb + 16);
    size_t tbl_bytes = (size_t)d * 256 * (1 + 2 * K) * sizeof(float);
    if (nw != 20 + tbl_bytes) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, 20 + tbl_bytes); return 3; }

    const float *tables = (const float*)(wb + 20);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *fac_sum = calloc(K, sizeof(float));
    float *fac_sq_sum = calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear = w0;
        memset(fac_sum, 0, K * sizeof(float));
        memset(fac_sq_sum, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *tbl = tables + (size_t)j * 256 * (1 + 2 * K) + xi[j] * (1 + 2 * K);
            linear += tbl[0];
            for (int f = 0; f < K; f++) {
                fac_sum[f] += tbl[1 + f];
                fac_sq_sum[f] += tbl[1 + K + f];
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            float s = fac_sum[f];
            inter += 0.5f * (s * s - fac_sq_sum[f]);
        }
        float score = linear + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```