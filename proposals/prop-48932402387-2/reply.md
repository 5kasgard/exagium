```hypothesis
Factorization Machine (FM) with per-field embeddings models pairwise feature interactions crucial for tabular data like Adult, while retaining linear inference cost O(d*K). It should beat label-linear (0.8524) by capturing interactions (e.g., education × occupation) that logistic regression misses. If dev accuracy ≤ 0.853 or inference cost ≥ 2× label-linear, the approach fails.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise factorized interactions.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Encodes ordinal as z-scored scalars, categorical as one-hot over training values (255=unseen).
Learns: global bias w0, per-column-value linear weights w[d][256], per-column-value embeddings v[d][256][K].
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). K=8 fixed.
Exports: magic 0x464D3100, d, K, C; float32 w0, w[d*256], v[d*256*K] (all little-endian)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x464D3100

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
    assert C == 2
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Build encodings: for each column, map 256 values -> feature indices
    # Ordinal: single feature (z-scored). Categorical: one-hot over seen values + unseen.
    enc_types = card["input"]["types"]
    col_feat_start = []
    col_feat_end = []
    feat_to_col = []
    feat_is_ordinal = []
    ordinal_mu = []
    ordinal_sd = []
    cat_vals = []
    n_feats = 0
    for j, t in enumerate(enc_types):
        col_feat_start.append(n_feats)
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            ordinal_mu.append(mu); ordinal_sd.append(sd)
            feat_is_ordinal.append(True)
            feat_to_col.extend([j])
            cat_vals.append(None)
            n_feats += 1
        else:
            vals = np.unique(X[:, j])
            cat_vals.append(vals)
            for _ in vals:
                feat_is_ordinal.append(False)
                feat_to_col.append(j)
            n_feats += len(vals)
        col_feat_end.append(n_feats)

    # Initialize parameters
    w0 = np.float32(0.0)
    w = np.zeros(n_feats, dtype=np.float32)
    v = (rng.uniform(-0.01, 0.01, (n_feats, K)) * np.sqrt(6.0 / (n_feats + K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]
            yi = y[idx]
            bsz = len(yi)

            # Build batch feature matrix (sparse: list of active feature indices per sample)
            # Since we have mixed ordinal (1 feat) and categorical (one-hot), we compute directly
            # Linear term: w0 + sum w[f] * x[f]
            # Interaction: 0.5 * sum_k ( (sum_f v[f,k] * x[f])^2 - sum_f (v[f,k]^2 * x[f]^2) )
            # For ordinal: x[f] = z-scored value. For categorical: x[f] = 1.0 for active category.

            linear = np.full(bsz, w0, dtype=np.float32)
            sum_v = np.zeros((bsz, K), dtype=np.float32)
            sum_v2 = np.zeros((bsz, K), dtype=np.float32)

            for j in range(d):
                xj = xi[:, j]
                f_start = col_feat_start[j]
                f_end = col_feat_end[j]
                if enc_types[j] == "ordinal":
                    f = f_start
                    z = (xj.astype(np.float32) - ordinal_mu[j]) / ordinal_sd[j]
                    linear += w[f] * z
                    for k in range(K):
                        vfk = v[f, k]
                        sum_v[:, k] += vfk * z
                        sum_v2[:, k] += vfk * vfk * z * z
                else:
                    vals = cat_vals[j]
                    for vi, val in enumerate(vals):
                        f = f_start + vi
                        mask = (xj == val)
                        if not np.any(mask):
                            continue
                        linear[mask] += w[f]
                        for k in range(K):
                            vfk = v[f, k]
                            sum_v[mask, k] += vfk
                            sum_v2[mask, k] += vfk * vfk

            interaction = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
            logits = linear + interaction
            probs = sigmoid(logits)
            grad = (probs - yi).astype(np.float32)  # dL/dlogit

            # Gradients
            gw0 = grad.mean()
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)

            for j in range(d):
                xj = xi[:, j]
                f_start = col_feat_start[j]
                f_end = col_feat_end[j]
                if enc_types[j] == "ordinal":
                    f = f_start
                    z = (xj.astype(np.float32) - ordinal_mu[j]) / ordinal_sd[j]
                    gw[f] = np.dot(grad, z) / bsz + L2 * w[f]
                    for k in range(K):
                        vfk = v[f, k]
                        # d(interaction)/dv[f,k] = (sum_v[:,k] - vfk * z) * z
                        gv[f, k] = np.dot(grad, (sum_v[:, k] - vfk * z) * z) / bsz + L2 * vfk
                else:
                    vals = cat_vals[j]
                    for vi, val in enumerate(vals):
                        f = f_start + vi
                        mask = (xj == val)
                        if not np.any(mask):
                            continue
                        gw[f] = grad[mask].mean() + L2 * w[f]
                        for k in range(K):
                            vfk = v[f, k]
                            gv[f, k] = grad[mask].mean() * (sum_v[mask, k] - vfk).mean() + L2 * vfk

            t += 1
            # Adam update
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)
            # v
            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * gv * gv
            m_v_hat = m_v / (1 - beta1 ** t)
            v_v_hat = v_v / (1 - beta2 ** t)
            v -= LR * m_v_hat / (np.sqrt(v_v_hat) + eps)

    # Export weights: we need per-column-value (256) tables for fast inference
    # For ordinal: single weight per column, but we expand to 256 using z-score formula
    # For categorical: weight per seen value, 0 for unseen (255)
    w_table = np.zeros((d, 256), dtype=np.float32)
    v_table = np.zeros((d, 256, K), dtype=np.float32)

    for j in range(d):
        if enc_types[j] == "ordinal":
            mu, sd = ordinal_mu[j], ordinal_sd[j]
            f = col_feat_start[j]
            w_table[j, :] = w[f] * ((np.arange(256) - mu) / sd).astype(np.float32)
            for k in range(K):
                v_table[j, :, k] = v[f, k] * ((np.arange(256) - mu) / sd).astype(np.float32)
        else:
            vals = cat_vals[j]
            f_start = col_feat_start[j]
            for vi, val in enumerate(vals):
                f = f_start + vi
                w_table[j, val] = w[f]
                v_table[j, val, :] = v[f, :]
            # unseen (255) stays zero

    # Pack: magic, d, K, C; w0; w_table[d*256]; v_table[d*256*K]
    out = struct.pack("<4i f", MAGIC, d, K, C, w0)
    out += w_table.astype("<f4").tobytes()
    out += v_table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Weights format: int32 magic(0x464D3100), d, K, C; float32 w0; float32 w[d][256]; float32 v[d][256][K]. */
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
    int32_t *hdi = (int32_t *)wb;
    if (nw < 16 || hdi[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdi[1], K = hdi[2], C = hdi[3];
    if (C != 2 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }

    float *ptr = (float *)(hdi + 4);
    float w0 = *ptr++;
    size_t w_sz = (size_t)d * 256;
    size_t v_sz = (size_t)d * 256 * K;
    if (nw != 16 + 4 + 4L * w_sz + 4L * v_sz) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *w = ptr; ptr += w_sz;
    const float *v = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        for (int kk = 0; kk < K; kk++) { sum_v[kk] = 0.0f; sum_v2[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            linear += w[(size_t)j * 256 + val];
            const float *vj = v + ((size_t)j * 256 + val) * K;
            for (int kk = 0; kk < K; kk++) {
                float vjk = vj[kk];
                sum_v[kk] += vjk;
                sum_v2[kk] += vjk * vjk;
            }
        }
        float interaction = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float sv = sum_v[kk];
            interaction += 0.5f * (sv * sv - sum_v2[kk]);
        }
        float logit = linear + interaction;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char best = prob > 0.5f ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```