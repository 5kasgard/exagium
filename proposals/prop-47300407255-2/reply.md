```hypothesis
Family: label-fm (Factorization Machine with rank-8 latent vectors). 
Why: Adult has mixed ordinal/categorical features; FM models all pairwise field interactions via low-rank dot products, which linear models miss and deep models over-parameterize. With 14 fields × 256 values = 3584 features, rank 8 adds only ~28k parameters, keeping inference fast. 
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or latency ≥ label-mlp16.
```

```python
"""Factorization Machine (degree 2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Weights format: magic 0x464D3130, int32 d, k, C; float32 w0, w[d*256], V[d*256*k]."""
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
    d = X.shape[1]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # feature index = col * 256 + value
    nfeat = d * 256
    # parameters
    w0 = np.float32(0.0)
    w = np.zeros(nfeat, dtype=np.float32)
    V = (rng.normal(0, math.sqrt(2.0 / nfeat), size=(nfeat, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    # precompute active feature indices for each example
    feat_idx = X.astype(np.int32) + (np.arange(d, dtype=np.int32) * 256)  # (n, d)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_feat = feat_idx[idx]          # (B, d)
            batch_y = y[idx].astype(np.float32) # (B,)
            B = len(batch_y)

            # gather parameters for active features
            w_act = w[batch_feat]               # (B, d)
            V_act = V[batch_feat]               # (B, d, K)

            # linear part
            lin = w0 + w_act.sum(axis=1)        # (B,)

            # FM interaction part: 0.5 * sum_f ( (sum_i V_if)^2 - sum_i V_if^2 )
            sum_V = V_act.sum(axis=1)           # (B, K)
            sum_V2 = (V_act * V_act).sum(axis=1) # (B, K)
            inter = 0.5 * ((sum_V * sum_V - sum_V2).sum(axis=1))  # (B,)

            score = lin + inter                  # (B,)
            # sigmoid
            p = 1.0 / (1.0 + np.exp(-score))
            grad = (p - batch_y).astype(np.float32)   # (B,)

            # gradients
            g_w0 = grad.mean()
            g_w = np.zeros_like(w)
            g_V = np.zeros_like(V)

            # scatter gradients
            # linear weights
            np.add.at(g_w, batch_feat.ravel(), grad.repeat(d))
            g_w /= B
            g_w += L2 * w

            # V gradients: for each active feature (b, j), grad_V = grad[b] * (sum_V[b] - V_act[b, j])
            # We can compute per example per field
            # sum_V is (B, K), V_act is (B, d, K)
            # grad_V_act = grad[:, None, None] * (sum_V[:, None, :] - V_act)  # (B, d, K)
            grad_V_act = grad[:, None, None] * (sum_V[:, None, :] - V_act)  # (B, d, K)
            np.add.at(g_V, batch_feat.ravel(), grad_V_act.reshape(-1, K))
            g_V /= B
            g_V += L2 * V

            # Adam updates
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_hat = m_w / (1 - beta1 ** t)
            v_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights.bin
    # magic, d, K, C
    header = struct.pack("<4i", 0x464D3130, d, K, C)
    # w0, w, V
    body = struct.pack("<f", w0) + w.astype("<f4").tobytes() + V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (one per field). Output: one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long nfeat = (long)d * 256;
    long expected = 16 + 4 + 4 * nfeat + 4 * nfeat * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    float w0 = ptr[0];
    const float *w = ptr + 1;
    const float *V = w + nfeat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = w0;
        // linear part
        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            score += w[idx];
        }
        // FM interaction part
        for (int f = 0; f < K; f++) {
            float sum = 0.0f, sum_sq = 0.0f;
            for (int j = 0; j < d; j++) {
                int idx = j * 256 + xi[j];
                float v = V[(long)idx * K + f];
                sum += v;
                sum_sq += v * v;
            }
            score += 0.5f * (sum * sum - sum_sq);
        }
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```