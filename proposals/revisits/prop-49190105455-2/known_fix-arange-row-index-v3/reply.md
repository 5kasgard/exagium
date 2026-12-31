```hypothesis
Family: label-fm (factorization machine with one-hot encoding for all 14 byte features, latent dim 8).
Why: Captures pairwise feature interactions with only ~32k parameters, inference is ~150 multiply-adds per item (much cheaper than MLP or GBDT), and should exceed linear accuracy on tabular data with mixed categorical/ordinal features.
Failure: If dev accuracy <= 0.8524 (label-linear) or cost > 1000 Ir/item.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes every feature as categorical (256 values) – ordinal columns are already quantile-binned.
FM: bias + linear per (feature,value) + 0.5*( (sum v)^2 - sum v^2 ) with latent dim K=8.
Adam lr=0.01, L2=1e-4, batch=64, epochs=50. Exports binary weights for infer.c."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 64, 50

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
    C = card["classes"]
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    lin = np.zeros((d, 256), np.float32)
    lat = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_lin, v_lin = np.zeros_like(lin), np.zeros_like(lin)
    m_lat, v_lat = np.zeros_like(lat), np.zeros_like(lat)
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    t = 0

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Gather
            lin_b = lin[np.arange(d), xb.T].T          # (B, d)
            lat_b = lat[np.arange(d), xb.T].transpose(1,0,2)  # (B, d, K)

            # Forward
            lin_sum = bias + lin_b.sum(axis=1)                     # (B,)
            lat_sum = lat_b.sum(axis=1)                            # (B, K)
            sum_sq = np.sum(lat_sum * lat_sum, axis=1)             # (B,)
            sq_sum = np.sum(lat_b * lat_b, axis=(1, 2))            # (B,)
            inter = 0.5 * (sum_sq - sq_sum)
            logit = lin_sum + inter
            p = sigmoid(logit)
            loss = -(yb * np.log(p + 1e-12) + (1 - yb) * np.log(1 - p + 1e-12)).mean()

            # Backward
            dlogit = (p - yb).astype(np.float32)                   # (B,)

            dbias = dlogit.mean()
            dlin_b = dlogit[:, None]                               # (B, 1)
            dlat_sum = dlogit[:, None] * lat_sum                   # (B, K)
            dlat_b = dlogit[:, None, None] * (lat_sum[:, None, :] - lat_b)  # (B, d, K)

            # Accumulate gradients into parameter space
            glin = np.zeros_like(lin)
            glat = np.zeros_like(lat)
            for j in range(d):
                idx_j = xb[:, j]
                np.add.at(glin[j], idx_j, dlin_b[:, 0])
                np.add.at(glat[j], idx_j, dlat_b[:, j, :])
            glin += L2 * lin
            glat += L2 * lat

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * dbias
            v_bias = beta2 * v_bias + (1 - beta2) * dbias * dbias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # lin
            m_lin = beta1 * m_lin + (1 - beta1) * glin
            v_lin = beta2 * v_lin + (1 - beta2) * glin * glin
            lin -= LR * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)
            # lat
            m_lat = beta1 * m_lat + (1 - beta1) * glat
            v_lat = beta2 * v_lat + (1 - beta2) * glat * glat
            lat -= LR * (m_lat / (1 - beta1 ** t)) / (np.sqrt(v_lat / (1 - beta2 ** t)) + eps)

    # Write weights.bin: magic, d, K, C; then bias, lin, lat (all float32 little-endian)
    magic = 0x464D31  # "FM1"
    hdr = struct.pack("<4i", magic, d, K, C)
    blob = hdr + struct.pack("<f", bias) + lin.astype("<f4").tobytes() + lat.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: one byte class index (0 or 1).
 * Weights format: int32 magic(0x464D31), d, K, C; float32 bias; float32 lin[d][256]; float32 lat[d][256][K]. */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = *p++;
    const float *lin = p; p += (long)d * 256;
    const float *lat = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lat_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_sum = bias;
        for (int j = 0; j < K; j++) lat_sum[j] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin_sum += lin[(long)j * 256 + v];
            const float *lv = lat + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) lat_sum[u] += lv[u];
        }

        float sum_sq = 0.0f, sq_sum = 0.0f;
        for (int u = 0; u < K; u++) {
            float val = lat_sum[u];
            sum_sq += val * val;
        }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lv = lat + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) sq_sum += lv[u] * lv[u];
        }
        float inter = 0.5f * (sum_sq - sq_sum);
        float logit = lin_sum + inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(lat_sum);
    return 0;
}
```