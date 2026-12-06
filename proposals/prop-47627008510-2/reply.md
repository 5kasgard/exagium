```hypothesis
Family: label-fm (factorization machine with per-byte lookup tables).
Why: Captures pairwise feature interactions via low-rank latent vectors, crucial for tabular data like Adult where combinations (e.g., education×occupation) matter. Per-byte tables handle ordinal/categorical uniformly; FM's O(d·k) inference is fast.
Failure: If dev accuracy ≤ label-linear (0.8524) or inference cost exceeds label-linear by >2×.
```

```python
"""Factorization Machine with per-byte lookup tables for tabular classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D3132, d, k, 0; float32 bias, linear[d*256], latent[d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100
MAGIC = 0x464D3132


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
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    bias = np.float32(0.0)
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    latent = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_lat, v_lat = np.zeros_like(latent), np.zeros_like(latent)
    t = 0

    y_float = y.astype(np.float32)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]          # (b, d)
            yi = y_float[idx]    # (b,)

            # Forward
            lin_sum = np.sum(linear[np.arange(d)[:, None], xi.T], axis=0)  # (b,)
            lat_sum = np.sum(latent[np.arange(d)[:, None], xi.T], axis=0)  # (b, K)
            lat_sq_sum = np.sum(latent[np.arange(d)[:, None], xi.T] ** 2, axis=0)  # (b, K)
            interaction = 0.5 * np.sum(lat_sum ** 2 - lat_sq_sum, axis=1)  # (b,)
            logit = bias + lin_sum + interaction
            p = 1.0 / (1.0 + np.exp(-logit))  # (b,)

            # Gradient w.r.t logit
            grad_logit = (p - yi).astype(np.float32)  # (b,)

            # Gradients
            g_bias = np.mean(grad_logit)
            # linear gradient: for each feature j, value v, add grad_logit[b] to linear[j, v]
            g_lin = np.zeros_like(linear)
            for j in range(d):
                np.add.at(g_lin[j], xi[:, j], grad_logit)
            g_lin /= BATCH

            # latent gradient: for each feature j, value v, add grad_logit[b] * (lat_sum[b] - latent[j, v]) to latent[j, v]
            g_lat = np.zeros_like(latent)
            for j in range(d):
                # lat_sum[b] - latent[j, xi[b, j]]  -> (b, K)
                diff = lat_sum - latent[j, xi[:, j]]
                # grad_logit[b] * diff[b, u] added to latent[j, xi[b, j], u]
                for u in range(K):
                    np.add.at(g_lat[j, :, u], xi[:, j], grad_logit * diff[:, u])
            g_lat /= BATCH

            # L2 regularization
            g_lin += L2 * linear
            g_lat += L2 * latent

            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            bias -= LR * (m_bias / (1 - 0.9 ** t)) / (np.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            linear -= LR * (m_lin / (1 - 0.9 ** t)) / (np.sqrt(v_lin / (1 - 0.999 ** t)) + 1e-8)
            # latent
            m_lat = 0.9 * m_lat + 0.1 * g_lat
            v_lat = 0.999 * v_lat + 0.001 * g_lat * g_lat
            latent -= LR * (m_lat / (1 - 0.9 ** t)) / (np.sqrt(v_lat / (1 - 0.999 ** t)) + 1e-8)

    # Write weights
    out = struct.pack("<4i", MAGIC, d, K, 0)
    out += np.array([bias], dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += latent.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2];
    if (d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *latent = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias;
        for (int u = 0; u < K; u++) { sum_v[u] = 0.0f; sum_v_sq[u] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += linear[(long)j * 256 + v];
            const float *lat = latent + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float lv = lat[u];
                sum_v[u] += lv;
                sum_v_sq[u] += lv * lv;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < K; u++) inter += sum_v[u] * sum_v[u] - sum_v_sq[u];
        score += 0.5f * inter;

        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```