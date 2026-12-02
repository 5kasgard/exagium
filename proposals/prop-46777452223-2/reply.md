```hypothesis
Family: label-fm (Factorization Machine with k=8 latent factors).
Why: Adult income has strong feature interactions (education×occupation, marital-status×sex, capital-gain×hours) that linear models miss; FM captures all pairwise interactions in O(d·k) time.
Failure: If dev accuracy ≤0.8524 (label-linear) or inference cost >1500 Ir/item, the interaction benefit doesn't justify the ~9× parameter increase.
```

```python
"""Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Exports: magic 0x464D31, d, K, C=2;
float32 linear[d][256], latent[d][256][K], bias."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    assert C == 2, "FM binary only"
    rng = np.random.default_rng(SEED)

    # Parameters: linear[d][256], latent[d][256][K], bias
    linear = np.zeros((d, 256), dtype=np.float32)
    latent = (rng.uniform(-1, 1, (d, 256, K)) * math.sqrt(6.0 / (256 * K))).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_lat, v_lat = np.zeros_like(latent), np.zeros_like(latent)
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)

    n = X.shape[0]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward
            lin_sum = bias + np.sum(linear[np.arange(d)[:, None], xb.T], axis=0)
            s_k = np.sum(latent[np.arange(d)[:, None], xb.T], axis=1)
            lat_sq = np.sum(latent[np.arange(d)[:, None], xb.T] ** 2, axis=1)
            sum_sq = np.sum(s_k ** 2, axis=1)
            sum_lat_sq = np.sum(lat_sq, axis=1)
            interaction = 0.5 * (sum_sq - sum_lat_sq)
            score = lin_sum + interaction
            p = 1.0 / (1.0 + np.exp(-score))
            grad = (p - yb).astype(np.float32)

            # Gradients
            g_lin = np.zeros_like(linear)
            g_lat = np.zeros_like(latent)
            g_bias = np.float32(0.0)

            g_bias += np.sum(grad)
            np.add.at(g_lin, (np.arange(d)[:, None], xb.T), grad)

            for j in range(d):
                v = xb[:, j]
                diff = s_k - latent[j, v]
                np.add.at(g_lat[j], v, grad[:, None] * diff)

            g_lin += L2 * linear
            g_lat += L2 * latent

            # Adam update
            t += 1
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            m_lin_hat = m_lin / (1 - beta1 ** t)
            v_lin_hat = v_lin / (1 - beta2 ** t)
            linear -= LR * m_lin_hat / (np.sqrt(v_lin_hat) + eps)

            m_lat = beta1 * m_lat + (1 - beta1) * g_lat
            v_lat = beta2 * v_lat + (1 - beta2) * g_lat * g_lat
            m_lat_hat = m_lat / (1 - beta1 ** t)
            v_lat_hat = v_lat / (1 - beta2 ** t)
            latent -= LR * m_lat_hat / (np.sqrt(v_lat_hat) + eps)

            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_bias_hat = m_bias / (1 - beta1 ** t)
            v_bias_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_bias_hat / (math.sqrt(v_bias_hat) + eps)

    # Export
    out = struct.pack("<4i", 0x464D31, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += latent.astype("<f4").tobytes()
    out += struct.pack("<f", bias)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0/1). */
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
    if (C != 2 || K < 1 || d < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * d * 256 + 4L * d * 256 * K + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *latent = linear + d * 256;
    const float *bias = latent + d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s_k = calloc(K, sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = *bias;
        for (int kk = 0; kk < K; kk++) s_k[kk] = 0.0f;
        float sum_lat_sq = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_j = linear + j * 256;
            const float *lat_j = latent + (long)j * 256 * K;
            score += lin_j[v];
            const float *lat_jv = lat_j + v * K;
            for (int kk = 0; kk < K; kk++) {
                float w = lat_jv[kk];
                s_k[kk] += w;
                sum_lat_sq += w * w;
            }
        }

        float sum_sq = 0.0f;
        for (int kk = 0; kk < K; kk++) sum_sq += s_k[kk] * s_k[kk];
        float interaction = 0.5f * (sum_sq - sum_lat_sq);
        score += interaction;

        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    free(s_k);
    return 0;
}
```