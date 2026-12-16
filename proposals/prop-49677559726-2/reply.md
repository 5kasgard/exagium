```hypothesis
Family: label-fm (Factorization Machine, rank 2).
Why: Adult has mixed ordinal/categorical features where pairwise interactions (e.g., education×occupation, marital×sex) are known to boost accuracy over linear models. A rank-2 FM adds only ~200 interaction parameters (vs 0 for linear, thousands for GBDT), training in seconds with the same Adam/L2 recipe as label-linear. Inference stays O(d·k) ≈ 70 FLOPs/item via precomputed per-byte tables, far below GBDT's 7k Ir/item.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 2000.
```
```python
"""Factorization Machine (rank k) for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal z-scored, categorical one-hot over training values (same as label-linear).
FM: logit = w0 + Σ w_i x_i + ½ Σ_f [(Σ V_if x_i)² - Σ V_if² x_i²].
Adam lr 1e-2, L2 1e-4, minibatch 64, epochs min(100, ceil(600000 / n)).
Exported as per-byte lookup tables: magic 0x464D3130, d, k, K, C, w0, table[d][256][1+2k] (float32)."""
import json, math, struct, sys

import numpy as np

K_RANK = 2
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

    # Build encodings: for each column j, for each byte value v, store (feat_idx, value) or (-1, 0)
    col_feat_idx = np.full((d, 256), -1, dtype=np.int32)
    col_feat_val = np.zeros((d, 256), dtype=np.float32)
    offsets = []
    K = 0
    for j, t in enumerate(card["input"]["types"]):
        offsets.append(K)
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            for bv in range(256):
                col_feat_idx[j, bv] = K
                col_feat_val[j, bv] = (bv - mu) / sd
            K += 1
        else:
            vals = np.unique(X[:, j])
            val_to_idx = {v: i for i, v in enumerate(vals)}
            for bv in range(256):
                if bv in val_to_idx:
                    col_feat_idx[j, bv] = K + val_to_idx[bv]
                    col_feat_val[j, bv] = 1.0
            K += len(vals)

    # Initialize parameters
    w0 = np.float32(0.0)
    w = np.zeros(K, np.float32)
    V = (rng.uniform(-0.01, 0.01, (K, K_RANK))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bs = len(idx)
            gw0 = np.float32(0.0)
            gw = np.zeros_like(w)
            gV = np.zeros_like(V)

            for i in idx:
                x = X[i]
                yy = y[i]
                # Gather non-zero features for this sample
                feat_indices = []
                feat_vals = []
                for j in range(d):
                    fi = col_feat_idx[j, x[j]]
                    if fi >= 0:
                        feat_indices.append(fi)
                        feat_vals.append(col_feat_val[j, x[j]])
                if not feat_indices:
                    continue
                fi_arr = np.array(feat_indices, dtype=np.int32)
                fv_arr = np.array(feat_vals, dtype=np.float32)

                # Forward
                linear = w0 + np.sum(w[fi_arr] * fv_arr)
                fm = np.float32(0.0)
                sum_Vf_v = np.zeros(K_RANK, np.float32)
                for f in range(K_RANK):
                    Vf = V[fi_arr, f]
                    sv = np.sum(Vf * fv_arr)
                    sum_Vf_v[f] = sv
                    fm += 0.5 * (sv * sv - np.sum(Vf * Vf * fv_arr * fv_arr))
                logit = linear + fm
                prob = 1.0 / (1.0 + np.exp(-logit))
                grad_logit = prob - yy

                # Backward
                gw0 += grad_logit
                gw[fi_arr] += grad_logit * fv_arr
                for f in range(K_RANK):
                    Vf = V[fi_arr, f]
                    gV[fi_arr, f] += grad_logit * fv_arr * (sum_Vf_v[f] - Vf * fv_arr)

            # Average and L2
            gw0 /= bs
            gw /= bs
            gV /= bs
            gw += L2 * w
            gV += L2 * V

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            m_hat = m_w / (1 - beta1 ** t)
            v_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Build inference table: table[j][v] = [lin_contrib, v_sum_0, v_sq_0, v_sum_1, v_sq_1, ...]
    table = np.zeros((d, 256, 1 + 2 * K_RANK), dtype=np.float32)
    for j in range(d):
        for bv in range(256):
            fi = col_feat_idx[j, bv]
            if fi >= 0:
                val = col_feat_val[j, bv]
                table[j, bv, 0] = w[fi] * val
                for f in range(K_RANK):
                    Vf = V[fi, f]
                    table[j, bv, 1 + 2 * f] = Vf * val
                    table[j, bv, 1 + 2 * f + 1] = Vf * Vf * val * val

    # Write weights.bin
    magic = 0x464D3130  # "FM10"
    header = struct.pack("<5i", magic, d, K_RANK, K, C)
    body = w0.astype("<f4").tobytes() + table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (rank k) inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class (0 or 1).
 * Weights format: magic 0x464D3130, int32 d, k, K, C; float32 w0; float32 table[d][256][1+2k]. */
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
    if (nw < 20 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], K = hd[3], C = hd[4];
    if (d != 14 || C != 2 || k != 2 || K <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    size_t table_floats = (size_t)d * 256 * (1 + 2 * k);
    size_t expected_bytes = 20 + 4 + 4 * table_floats;
    if ((size_t)nw != expected_bytes) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected_bytes); return 3; }

    const float *p = (const float *)(hd + 5);
    float w0 = p[0];
    const float *table = p + 1;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if (rec_len != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float acc_linear = w0;
        float sum_vf[2] = {0.0f, 0.0f};
        float sum_vf_sq[2] = {0.0f, 0.0f};

        for (int j = 0; j < d; j++) {
            const float *t = table + ((size_t)j * 256 + xi[j]) * (1 + 2 * k);
            acc_linear += t[0];
            for (int f = 0; f < k; f++) {
                sum_vf[f] += t[1 + 2 * f];
                sum_vf_sq[f] += t[1 + 2 * f + 1];
            }
        }

        float logit = acc_linear;
        for (int f = 0; f < k; f++) {
            logit += 0.5f * (sum_vf[f] * sum_vf[f] - sum_vf_sq[f]);
        }
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```