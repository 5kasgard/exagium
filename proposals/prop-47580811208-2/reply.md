```hypothesis
We propose a Factorization Machine family "label-fm". It models pairwise feature interactions via low-rank embeddings (k=8), capturing non-linear combinations of the mixed ordinal/categorical features that a linear model misses. The model uses one FM for binary classification (score>0 => class 1), keeping parameters modest (~36k) and inference fast (O(k*d) per item). If dev accuracy does not exceed label-linear's 0.8524 or instructions/item exceed ~1500, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks (binary).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports weights.bin with per-column mappings and FM parameters."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
K = 8                # embedding size
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 30
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

MAGIC = 0x464D3130  # 'FM10'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])          # list of 14-byte records
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0/1
    n = len(X_bytes)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    assert d == 14 and n == len(y)

    # ---------- Build feature mapping ----------
    # For each column: ordinal -> (mean, std, feat_idx); categorical -> map[256] -> feat_idx (65535 for unseen)
    col_info = []  # list of dicts per column
    F = 0
    # First pass: collect stats
    X_arr = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d)
    for j, t in enumerate(types):
        if t == "ordinal":
            vals = X_arr[:, j].astype(np.float64)
            mu, sd = vals.mean(), vals.std()
            if sd == 0: sd = 1.0
            col_info.append({"type": 0, "mean": float(mu), "std": float(sd), "feat_idx": F})
            F += 1
        else:  # categorical
            seen = np.unique(X_arr[:, j])
            # map each seen value to a feature index
            mapping = np.full(256, 65535, dtype=np.uint16)
            for v in seen:
                mapping[v] = F
                F += 1
            col_info.append({"type": 1, "mapping": mapping})

    # ---------- Convert all examples to sparse (indices, values) ----------
    # Each example: list of (feat_idx, value) for active features
    all_indices = []
    all_values = []
    for i in range(n):
        xi = X_arr[i]
        idxs = []
        vals = []
        for j, t in enumerate(types):
            info = col_info[j]
            if info["type"] == 0:  # ordinal
                x = (xi[j] - info["mean"]) / info["std"]
                idxs.append(info["feat_idx"])
                vals.append(x)
            else:  # categorical
                fid = info["mapping"][xi[j]]
                if fid != 65535:
                    idxs.append(fid)
                    vals.append(1.0)
        all_indices.append(np.array(idxs, dtype=np.int32))
        all_values.append(np.array(vals, dtype=np.float32))

    # ---------- Initialize parameters ----------
    rng = np.random.default_rng(SEED)
    w0 = 0.0
    w = np.zeros(F, dtype=np.float32)
    v = (rng.normal(0, 0.01, size=(F, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    t = 0

    # ---------- Training loop ----------
    idx_all = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(idx_all)
        for start in range(0, n, BATCH):
            batch_idx = idx_all[start:start+BATCH]
            bs = len(batch_idx)
            # Build dense batch matrices (bs, F)
            X_batch = np.zeros((bs, F), dtype=np.float32)
            for b, i in enumerate(batch_idx):
                X_batch[b, all_indices[i]] = all_values[i]
            y_batch = y[batch_idx].astype(np.float32)

            # Forward
            linear = X_batch @ w + w0                     # (bs,)
            s = X_batch @ v                               # (bs, K)
            s2 = (X_batch ** 2) @ (v ** 2)                # (bs, K)
            pairwise = 0.5 * np.sum(s * s - s2, axis=1)   # (bs,)
            score = linear + pairwise
            p = 1.0 / (1.0 + np.exp(-score))              # sigmoid
            grad = p - y_batch                            # (bs,)

            # Gradients
            gw0 = grad.mean()
            gw = (X_batch.T @ grad) / bs + L2 * w
            # gv = (X_batch.T @ (grad[:, None] * (s - v * X_batch[:, :, None]?))) 
            # We need per-example: for each feature i, grad_example * x_i * (s_f - v_i x_i)
            # Vectorized: gv = (X_batch.T @ (grad[:, None] * s)) - ( (X_batch**2).T @ (grad[:, None] * v) ) all divided by bs + L2*v
            # s is (bs, K), v is (F, K)
            # grad[:, None] * s -> (bs, K)
            term1 = X_batch.T @ (grad[:, None] * s)       # (F, K)
            term2 = (X_batch ** 2).T @ (grad[:, None] * v) # (F, K)
            gv = (term1 - term2) / bs + L2 * v

            # Adam update
            t += 1
            # w0
            m_w0 = BETA1 * m_w0 + (1 - BETA1) * gw0
            v_w0 = BETA2 * v_w0 + (1 - BETA2) * gw0 * gw0
            m_w0_hat = m_w0 / (1 - BETA1 ** t)
            v_w0_hat = v_w0 / (1 - BETA2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + EPS)

            # w
            m_w = BETA1 * m_w + (1 - BETA1) * gw
            v_w = BETA2 * v_w + (1 - BETA2) * gw * gw
            m_w_hat = m_w / (1 - BETA1 ** t)
            v_w_hat = v_w / (1 - BETA2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + EPS)

            # v
            m_v = BETA1 * m_v + (1 - BETA1) * gv
            v_v = BETA2 * v_v + (1 - BETA2) * gv * gv
            m_v_hat = m_v / (1 - BETA1 ** t)
            v_v_hat = v_v / (1 - BETA2 ** t)
            v -= LR * m_v_hat / (np.sqrt(v_v_hat) + EPS)

    # ---------- Write weights.bin ----------
    out = bytearray()
    out += struct.pack("<iiiii", MAGIC, d, K, F, 2)  # C=2 for binary
    for j in range(d):
        info = col_info[j]
        out += struct.pack("<b", info["type"])
        if info["type"] == 0:
            out += struct.pack("<ffI", info["mean"], info["std"], info["feat_idx"])
        else:
            out += struct.pack("<256H", *info["mapping"])
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary label tasks.
 * ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output record: 1 byte (class 0/1). */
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
    unsigned char *xb = N ? slurp(argv[2], &nx) : NULL;

    // Parse header
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3130) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 14 || C != 2 || K <= 0 || F <= 0) { fprintf(stderr, "bad header values\n"); return 3; }

    unsigned char *p = wb + 20;
    // Column info arrays
    int *col_type = malloc(d * sizeof(int));
    float *col_mean = malloc(d * sizeof(float));
    float *col_std = malloc(d * sizeof(float));
    int32_t *col_feat_idx = malloc(d * sizeof(int32_t));
    uint16_t **col_map = malloc(d * sizeof(uint16_t *));

    for (int j = 0; j < d; j++) {
        col_type[j] = *p++;
        if (col_type[j] == 0) { // ordinal
            col_mean[j] = *(float *)p; p += 4;
            col_std[j] = *(float *)p; p += 4;
            col_feat_idx[j] = *(int32_t *)p; p += 4;
            col_map[j] = NULL;
        } else { // categorical
            col_map[j] = (uint16_t *)p;
            p += 256 * 2;
            col_mean[j] = col_std[j] = 0.0f;
            col_feat_idx[j] = -1;
        }
    }

    // Parameters
    if (p + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
    float w0 = *(float *)p; p += 4;
    float *w = (float *)p; p += F * 4;
    float *v = (float *)p; p += (long)F * K * 4;

    // Validate total size
    long expected = p - wb;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    // Temporary arrays for inference
    float *s = malloc(K * sizeof(float));
    float *sum_v2_x2 = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xb, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = w0;
        for (int f = 0; f < K; f++) { s[f] = 0.0f; sum_v2_x2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            if (col_type[j] == 0) { // ordinal
                float x = (xi[j] - col_mean[j]) / col_std[j];
                int idx = col_feat_idx[j];
                score += w[idx] * x;
                float *vi = v + (long)idx * K;
                for (int f = 0; f < K; f++) {
                    float vv = vi[f];
                    s[f] += vv * x;
                    sum_v2_x2[f] += vv * vv * x * x;
                }
            } else { // categorical
                uint16_t idx = col_map[j][xi[j]];
                if (idx != 65535) {
                    float x = 1.0f;
                    score += w[idx] * x;
                    float *vi = v + (long)idx * K;
                    for (int f = 0; f < K; f++) {
                        float vv = vi[f];
                        s[f] += vv * x;
                        sum_v2_x2[f] += vv * vv * x * x;
                    }
                }
            }
        }
        for (int f = 0; f < K; f++) {
            score += 0.5f * (s[f] * s[f] - sum_v2_x2[f]);
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(col_type); free(col_mean); free(col_std); free(col_feat_idx); free(col_map);
    free(s); free(sum_v2_x2);
    free(wb); free(xb);
    return 0;
}
```