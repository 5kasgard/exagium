```hypothesis
Factorization machines (FM) capture pairwise feature interactions via low-rank embeddings, which are crucial for tabular data like Adult where feature combinations (e.g., education × occupation) strongly predict income. A binary FM with latent dimension k=4 adds only ~71 KB of weights (vs ~28 KB for linear) and computes interactions in O(d·k) time per item, staying well below MLP cost. If dev accuracy does not exceed label-linear's 0.8524, the hypothesis fails.
```

```python
"""Factorization machine for binary tabular classification (label-fm).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Weights format: magic 0x464D4C31 ('FML1'), int32 d, k, C; float32 linear_emb[d*256],
latent_emb[d*256*k], bias."""
import json, math, struct, sys

import numpy as np

K = 4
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
    d = X.shape[1]
    C = card["classes"]
    assert C == 2, "FM binary classifier expects 2 classes"
    rng = np.random.default_rng(SEED)

    # parameters
    linear_emb = (rng.normal(0, 0.01, (d, 256))).astype(np.float32)
    latent_emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_lin = np.zeros_like(linear_emb); v_lin = np.zeros_like(linear_emb)
    m_lat = np.zeros_like(latent_emb); v_lat = np.zeros_like(latent_emb)
    m_b = 0.0; v_b = 0.0
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            lin_part = bias + np.sum(linear_emb[np.arange(d), xb.T], axis=0)  # (B,)
            lat_sum = np.zeros((B, K), dtype=np.float32)
            lat_sq_sum = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                v = latent_emb[j, xb[:, j], :]   # (B, K)
                lat_sum += v
                lat_sq_sum += v * v
            inter = 0.5 * np.sum(lat_sum * lat_sum - lat_sq_sum, axis=1)
            scores = lin_part + inter

            # loss gradient (binary cross-entropy with logits)
            p = 1.0 / (1.0 + np.exp(-scores))
            d_scores = (p - yb) / B   # (B,)

            # gradients
            grad_lin = np.zeros_like(linear_emb)
            for j in range(d):
                np.add.at(grad_lin[j], xb[:, j], d_scores)
            grad_lin += 2 * L2 * linear_emb

            grad_lat = np.zeros_like(latent_emb)
            for j in range(d):
                v = latent_emb[j, xb[:, j], :]   # (B, K)
                # d(inter)/d(v) = d_scores * (lat_sum - v) per factor
                grad = d_scores[:, None] * (lat_sum - v)   # (B, K)
                for f in range(K):
                    np.add.at(grad_lat[j, :, f], xb[:, j], grad[:, f])
            grad_lat += 2 * L2 * latent_emb

            grad_b = np.sum(d_scores)

            # Adam update
            t += 1
            for param, grad, m, v in [
                (linear_emb, grad_lin, m_lin, v_lin),
                (latent_emb, grad_lat, m_lat, v_lat),
            ]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            m_b = 0.9 * m_b + 0.1 * grad_b
            v_b = 0.999 * v_b + 0.001 * grad_b * grad_b
            m_b_hat = m_b / (1 - 0.9 ** t)
            v_b_hat = v_b / (1 - 0.999 ** t)
            bias -= LR * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)

    # write weights
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += linear_emb.astype("<f4").tobytes()
    out += latent_emb.astype("<f4").tobytes()
    out += np.array([bias], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization machine inference for binary classification: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (d * 256 + d * 256 * K + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear_emb = (const float *)(hd + 4);
    const float *latent_emb = linear_emb + d * 256;
    const float bias = latent_emb[d * 256 * K];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lat_sum = (float *)malloc(K * sizeof(float));
    float *lat_sq_sum = (float *)malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias;
        for (int f = 0; f < K; f++) { lat_sum[f] = 0.0f; lat_sq_sum[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int val = xi[j];
            score += linear_emb[j * 256 + val];
            const float *lat = latent_emb + (j * 256 + val) * K;
            for (int f = 0; f < K; f++) {
                float v = lat[f];
                lat_sum[f] += v;
                lat_sq_sum[f] += v * v;
            }
        }
        for (int f = 0; f < K; f++) {
            score += 0.5f * (lat_sum[f] * lat_sum[f] - lat_sq_sum[f]);
        }

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(lat_sum); free(lat_sq_sum);
    return 0;
}
```