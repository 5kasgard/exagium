```hypothesis
Factorization Machine (FM) with k=4 factors on the same expanded features as label-linear.
Captures all pairwise interactions via low-rank factorization, crucial for Adult where
feature combinations (e.g., education×occupation, marital×sex) are predictive.
Inference cost stays low: only 14 non-zero features per example → ~14×k×2 FMA per item.
Expected: dev accuracy > 0.855 at ~1500 Ir/item. Fails if accuracy ≤ 0.8524 or Ir/item > 3000.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only. Encodes ordinal as z-scored continuous, categorical as one-hot.
Learns bias w0, linear weights w[d], factor matrix V[d,k] (k=4) via Adam on logistic loss.
Exports: magic 0x464D3100, d, k, w0, w[d], V[d,k] (row-major float32)."""
import json, math, struct, sys

import numpy as np

K = 4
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
    rng = np.random.default_rng(SEED)

    # Build encoding matrices (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    # Expanded feature matrix Z (n x d)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, d = Z.shape

    # Precompute non-zero indices per example for fast FM gradient
    nz_idx = [np.where(Z[i] != 0)[0].astype(np.int32) for i in range(n)]
    nz_val = [Z[i][nz_idx[i]] for i in range(n)]

    # Initialize parameters
    w0 = np.float32(0.0)
    w = np.zeros(d, np.float32)
    V = (rng.normal(0, 0.01, (d, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bs = len(idx)
            # Accumulate gradients
            gw0 = 0.0
            gw = np.zeros(d, np.float32)
            gV = np.zeros((d, K), np.float32)

            for i in idx:
                xi_idx = nz_idx[i]
                xi_val = nz_val[i]
                # FM forward: f = w0 + sum(w_j x_j) + 0.5 * sum_f ( (sum_j V_jf x_j)^2 - sum_j V_jf^2 x_j^2 )
                linear = w0 + np.dot(w[xi_idx], xi_val)
                interaction = 0.0
                for f in range(K):
                    Vxf = np.dot(V[xi_idx, f], xi_val)
                    V2xf = np.dot(V[xi_idx, f] ** 2, xi_val ** 2)
                    interaction += Vxf * Vxf - V2xf
                score = linear + 0.5 * interaction
                # Logistic loss gradient: sigmoid(score) - y
                p = 1.0 / (1.0 + math.exp(-score))
                grad = np.float32(p - y[i])

                gw0 += grad
                gw[xi_idx] += grad * xi_val
                for f in range(K):
                    Vxf = np.dot(V[xi_idx, f], xi_val)
                    # d/df interaction = Vxf * x_j - V_jf * x_j^2
                    gV[xi_idx, f] += grad * (Vxf * xi_val - V[xi_idx, f] * (xi_val ** 2))

            # Average and add L2
            gw0 /= bs
            gw /= bs; gw += L2 * w
            gV /= bs; gV += L2 * V

            t += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            # Update w0
            m_w0 = b1 * m_w0 + (1 - b1) * gw0
            v_w0 = b2 * v_w0 + (1 - b2) * (gw0 * gw0)
            m_hat = m_w0 / (1 - b1 ** t)
            v_hat = v_w0 / (1 - b2 ** t)
            w0 -= LR * m_hat / (math.sqrt(v_hat) + eps)

            # Update w
            m_w = b1 * m_w + (1 - b1) * gw
            v_w = b2 * v_w + (1 - b2) * (gw * gw)
            w -= LR * (m_w / (1 - b1 ** t)) / (np.sqrt(v_w / (1 - b2 ** t)) + eps)

            # Update V
            m_V = b1 * m_V + (1 - b1) * gV
            v_V = b2 * v_V + (1 - b2) * (gV * gV)
            V -= LR * (m_V / (1 - b1 ** t)) / (np.sqrt(v_V / (1 - b2 ** t)) + eps)

    # Export weights
    # Build per-original-feature lookup tables for fast inference: for each original byte j (0..13) and value v (0..255),
    # store contribution to linear term (w) and each factor (V)
    # Actually, we can export w0, and for each original feature j: 256 x (1 + K) table
    # But simpler: export the expanded w and V, and in C we do the same encoding.
    # However, C doesn't have the encoding matrices. So we must bake encoding into lookup tables.
    # For each original feature j (0..13), value v (0..255):
    #   linear_contrib[j][v] = sum over expanded dims in E_j[v] of w[dim]
    #   factor_contrib[j][v][f] = sum over expanded dims in E_j[v] of V[dim, f]
    # For ordinal: E_j[v] is scalar (z-scored), so linear_contrib = w_j * scaled_v, factor_contrib = V_j * scaled_v
    # For categorical: E_j[v] is one-hot, so linear_contrib = w[dim] if v in training else 0, similarly for V.

    d_orig = card["input"]["bytes"]
    linear_table = np.zeros((d_orig, 256), np.float32)
    factor_table = np.zeros((d_orig, 256, K), np.float32)

    off = 0
    for j, E in enumerate(enc):
        ncols = E.shape[1]
        # linear_table[j, v] = E[v] @ w[off:off+ncols]
        linear_table[j] = E @ w[off:off + ncols]
        # factor_table[j, v, f] = E[v] @ V[off:off+ncols, f]
        for f in range(K):
            factor_table[j, :, f] = E @ V[off:off + ncols, f]
        off += ncols

    magic = 0x464D3100  # 'FM1\0'
    out = struct.pack("<4i", magic, d_orig, K, 1)
    out += struct.pack("<f", w0)
    out += linear_table.astype("<f4").tobytes()
    out += factor_table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d_orig bytes per record. Output: 1 byte class (0 or 1).
 * Weights format: magic(0x464D3100), d_orig, K, 1; float w0; float linear[d_orig][256]; float factor[d_orig][256][K] */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], dummy = hd[3];
    if (d != 14 || K != 4 || dummy != 1) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = *p++;                          // bias
    const float (*linear)[256] = (const float (*)[256])p; p += d * 256;
    const float (*factor)[256][4] = (const float (*)[256][4])p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = w0;
        float sum_vx[4] = {0}, sum_v2x2[4] = {0};

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += linear[j][v];
            for (int f = 0; f < 4; f++) {
                float fv = factor[j][v][f];
                sum_vx[f] += fv;
                sum_v2x2[f] += fv * fv;
            }
        }
        for (int f = 0; f < 4; f++) {
            score += 0.5f * (sum_vx[f] * sum_vx[f] - sum_v2x2[f]);
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```