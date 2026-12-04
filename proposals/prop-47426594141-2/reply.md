```hypothesis
We propose a factorization machine (FM) with latent dimension 8. It models all pairwise feature interactions via low-rank vectors, which is well-suited for tabular data with mixed categorical and ordinal features. Training uses Adam with L2 regularization; inference requires only 14*(1+k) additions and k multiplications per item (k=8), keeping CPU cost low. If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-mlp16 (~2325 Ir/item), the model fails its goal.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x464D0001, d, k, C, w0, then per-column 256*(1+k) float32
lookup tables (linear_part, then vector_part)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 20
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    assert C == 2

    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]

    # Preprocess: build per-column feature maps
    col_info = []
    for j, t in enumerate(types):
        col = X_raw[:, j]
        if t == "ordinal":
            mu = col.mean()
            sd = col.std() or 1.0
            # scaled value for each possible byte 0..255
            scaled = ((np.arange(256, dtype=np.float32) - mu) / sd).astype(np.float32)
            col_info.append(("ordinal", scaled, 1))
        else:
            # categorical: map each seen value to a feature index
            vals = np.unique(col)
            # unseen (255) gets index -1, we'll handle separately
            map_arr = np.full(256, -1, dtype=np.int32)
            for idx, v in enumerate(vals):
                map_arr[v] = idx
            col_info.append(("categorical", map_arr, len(vals)))

    # Convert training data to list of (col, feat_idx, value) per example
    # We'll store as list of lists for simplicity (n small)
    train_data = []
    for i in range(n):
        xi = X_raw[i]
        feats = []
        for j, (typ, info, nf) in enumerate(col_info):
            b = xi[j]
            if typ == "ordinal":
                val = info[b]
                feats.append((j, 0, val))
            else:
                idx = info[b]
                if idx >= 0:
                    feats.append((j, idx, 1.0))
                # else unseen: skip (implicit zero)
        train_data.append(feats)

    # Parameter initialization
    rng = np.random.default_rng(SEED)
    w0 = np.float32(0.0)
    # For each column, we have nf features. Store w and v (k) per feature.
    w_col = []  # list of arrays (nf,)
    v_col = []  # list of arrays (nf, K)
    for j, (typ, info, nf) in enumerate(col_info):
        w_col.append(np.zeros(nf, dtype=np.float32))
        v_col.append(rng.normal(0, 0.01, size=(nf, K)).astype(np.float32))

    # Adam moments
    m_w0, v_w0 = 0.0, 0.0
    m_w = [np.zeros_like(w) for w in w_col]
    v_w = [np.zeros_like(w) for w in w_col]
    m_v = [np.zeros_like(v) for v in v_col]
    v_v = [np.zeros_like(v) for v in v_col]

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            batch_size = len(idx)
            # Accumulators for gradients
            gw0 = 0.0
            gw = [np.zeros_like(w) for w in w_col]
            gv = [np.zeros_like(v) for v in v_col]

            for i in idx:
                feats = train_data[i]
                yi = y[i]
                # Compute sum_v = V^T * x  (size K)
                sum_v = np.zeros(K, dtype=np.float32)
                for (col, fid, xval) in feats:
                    sum_v += v_col[col][fid] * xval
                # Linear part
                linear = w0
                for (col, fid, xval) in feats:
                    linear += w_col[col][fid] * xval
                # Interaction
                inter = 0.5 * (np.dot(sum_v, sum_v) - np.sum(sum_v * sum_v))
                score = linear + inter
                prob = 1.0 / (1.0 + math.exp(-score))
                dloss = prob - yi  # derivative of BCE w.r.t score

                gw0 += dloss
                for (col, fid, xval) in feats:
                    gw[col][fid] += dloss * xval + L2 * w_col[col][fid]
                    # dv = dloss * xval * (sum_v - v * xval) + L2 * v
                    gv[col][fid] += dloss * xval * (sum_v - v_col[col][fid] * xval) + L2 * v_col[col][fid]

            # Average gradients over batch
            gw0 /= batch_size
            for col in range(d):
                gw[col] /= batch_size
                gv[col] /= batch_size

            # Adam update
            t += 1
            # w0
            m_w0 = BETA1 * m_w0 + (1 - BETA1) * gw0
            v_w0 = BETA2 * v_w0 + (1 - BETA2) * gw0 * gw0
            m_hat = m_w0 / (1 - BETA1 ** t)
            v_hat = v_w0 / (1 - BETA2 ** t)
            w0 -= LR * m_hat / (math.sqrt(v_hat) + EPS)

            for col in range(d):
                m_w[col] = BETA1 * m_w[col] + (1 - BETA1) * gw[col]
                v_w[col] = BETA2 * v_w[col] + (1 - BETA2) * gw[col] * gw[col]
                m_hat = m_w[col] / (1 - BETA1 ** t)
                v_hat = v_w[col] / (1 - BETA2 ** t)
                w_col[col] -= LR * m_hat / (np.sqrt(v_hat) + EPS)

                m_v[col] = BETA1 * m_v[col] + (1 - BETA1) * gv[col]
                v_v[col] = BETA2 * v_v[col] + (1 - BETA2) * gv[col] * gv[col]
                m_hat = m_v[col] / (1 - BETA1 ** t)
                v_hat = v_v[col] / (1 - BETA2 ** t)
                v_col[col] -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Build lookup tables for inference: per column, per byte (0..255) -> linear_part, vector_part
    # linear_part: float32, vector_part: K float32
    tables = []
    for j, (typ, info, nf) in enumerate(col_info):
        lin = np.zeros(256, dtype=np.float32)
        vec = np.zeros((256, K), dtype=np.float32)
        if typ == "ordinal":
            scaled = info  # 256 floats
            wj = w_col[j][0]
            vj = v_col[j][0]
            lin[:] = wj * scaled
            vec[:] = vj * scaled[:, None]
        else:
            map_arr = info
            for b in range(256):
                fid = map_arr[b]
                if fid >= 0:
                    lin[b] = w_col[j][fid]
                    vec[b] = v_col[j][fid]
                # else unseen: leave as zeros
        tables.append((lin, vec))

    # Write weights.bin
    magic = 0x464D0001
    header = struct.pack("<4i f", magic, d, K, C, w0)
    body = bytearray()
    for lin, vec in tables:
        body += lin.astype("<f4").tobytes()
        body += vec.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0 or 1). */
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | (uint32_t)wb[3]<<24;
    if (magic != 0x464D0001) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t d = *(int32_t*)(wb+4);
    int32_t K = *(int32_t*)(wb+8);
    int32_t C = *(int32_t*)(wb+12);
    float w0 = *(float*)(wb+16);
    if (d != 14 || K != 8 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    size_t per_col = 256 * (1 + K) * sizeof(float);
    size_t expected = 20 + d * per_col;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expected); return 3; }

    const float *lin_tab[d];
    const float *vec_tab[d];
    const unsigned char *p = wb + 20;
    for (int j = 0; j < d; j++) {
        lin_tab[j] = (const float*)p; p += 256 * sizeof(float);
        vec_tab[j] = (const float*)p; p += 256 * K * sizeof(float);
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float vec_sum[K];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        for (int u = 0; u < K; u++) vec_sum[u] = 0.0f;
        for (int j = 0; j < d; j++) {
            uint8_t b = xi[j];
            linear += lin_tab[j][b];
            const float *v = vec_tab[j] + b * K;
            for (int u = 0; u < K; u++) vec_sum[u] += v[u];
        }
        float sum_sq = 0.0f, sq_sum = 0.0f;
        for (int u = 0; u < K; u++) {
            sum_sq += vec_sum[u];
            sq_sum += vec_sum[u] * vec_sum[u];
        }
        float inter = 0.5f * (sum_sq * sum_sq - sq_sum);
        float score = linear + inter;
        float prob = 1.0f / (1.0f + expf(-score));
        unsigned char best = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```