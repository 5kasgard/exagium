```hypothesis
We propose a factorization machine (label-fm) with logistic loss. FM models all pairwise feature interactions via low-rank latent vectors (K=8), which is highly effective for tabular data with mixed categorical/ordinal features like Adult. It should beat label-linear (0.8524) because interactions (e.g., education × occupation) are predictive. If dev accuracy ≤ 0.8524 or latency > 2× label-linear, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
K = 8
LR = 0.01
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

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
    types = card["input"]["types"]
    C = card["classes"]
    assert C == 2

    # Build encoding on full training data
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(('ordinal', mu, sd))
        else:
            vals = np.unique(X[:, j])
            map_arr = np.full(256, -1, dtype=np.int32)
            map_arr[vals] = np.arange(len(vals))
            enc.append(('categorical', vals, map_arr))

    # Build encoded matrix Z
    d_enc = sum(1 if e[0]=='ordinal' else len(e[1]) for e in enc)
    Z = np.zeros((X.shape[0], d_enc), dtype=np.float32)
    feature_to_cols = []
    col = 0
    for j, e in enumerate(enc):
        if e[0] == 'ordinal':
            mu, sd = e[1], e[2]
            Z[:, col] = (X[:, j] - mu) / sd
            feature_to_cols.append([col])
            col += 1
        else:
            vals, map_arr = e[1], e[2]
            indices = map_arr[X[:, j]]
            for i, val_idx in enumerate(indices):
                if val_idx >= 0:
                    Z[i, col + val_idx] = 1.0
            feature_to_cols.append(list(range(col, col + len(vals))))
            col += len(vals)

    # Initialize FM parameters
    rng = np.random.default_rng(SEED)
    w0 = 0.0
    w = np.zeros(d_enc, dtype=np.float32)
    V = rng.normal(0, 0.01, (d_enc, K)).astype(np.float32)

    # Adam state
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_w0, v_w0 = 0.0, 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    n = X.shape[0]
    num_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(num_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z = Z[idx]
            yy = y[idx]
            # Forward
            linear = z @ w
            zV = z @ V
            z2 = z * z
            V2 = V * V
            zV2 = z2 @ V2
            interaction = 0.5 * np.sum(zV * zV - zV2, axis=1)
            logits = w0 + linear + interaction
            p = 1.0 / (1.0 + np.exp(-logits))
            grad_logits = (p - yy).astype(np.float32)
            # Gradients
            grad_w0 = np.mean(grad_logits)
            grad_w = (z.T @ grad_logits) / BATCH + L2 * w
            grad_V = (z.T @ (grad_logits[:, None] * zV)) / BATCH - (z2.T @ (grad_logits[:, None] * V)) / BATCH + L2 * V
            # Adam update
            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * grad_w0 * grad_w0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * grad_w * grad_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Build lookup tables
    linear_table = np.zeros((d, 256), dtype=np.float32)
    latent_table = np.zeros((d, 256, K), dtype=np.float32)
    for j in range(d):
        e = enc[j]
        if e[0] == 'ordinal':
            mu, sd = e[1], e[2]
            col_idx = feature_to_cols[j][0]
            w_j = w[col_idx]
            V_j = V[col_idx]
            for b in range(256):
                val = (b - mu) / sd
                linear_table[j, b] = w_j * val
                latent_table[j, b] = V_j * val
        else:
            vals, map_arr = e[1], e[2]
            cols = feature_to_cols[j]
            for b in range(256):
                idx = map_arr[b]
                if idx >= 0:
                    col_idx = cols[idx]
                    linear_table[j, b] = w[col_idx]
                    latent_table[j, b] = V[col_idx]
                else:
                    linear_table[j, b] = 0.0
                    latent_table[j, b] = 0.0

    # Write weights.bin
    magic = 0x464D504C  # "FMPL"
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", w0)
    out += linear_table.astype("<f4").tobytes()
    out += latent_table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x464D504C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *linear_table = p + 1;
    const float *latent_table = linear_table + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_latent = calloc(K, sizeof(float));
    float *sum_latent_sq = calloc(K, sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float sum_linear = w0;
        memset(sum_latent, 0, K * sizeof(float));
        memset(sum_latent_sq, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            unsigned char b = xi[j];
            sum_linear += linear_table[(long)j * 256 + b];
            const float *lat = latent_table + ((long)j * 256 + b) * K;
            for (int kk = 0; kk < K; kk++) {
                float v = lat[kk];
                sum_latent[kk] += v;
                sum_latent_sq[kk] += v * v;
            }
        }
        float interaction = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float s = sum_latent[kk];
            interaction += s * s - sum_latent_sq[kk];
        }
        interaction *= 0.5f;
        float score = sum_linear + interaction;
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    free(sum_latent);
    free(sum_latent_sq);
    return 0;
}
```