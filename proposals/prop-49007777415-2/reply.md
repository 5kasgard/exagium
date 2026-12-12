```hypothesis
Family: label-fm (Factorization Machine with linear term).
Why: Adult income depends on feature interactions (e.g., education×occupation, marital-status×age).
FM models all pairwise interactions via K=8 embeddings per feature value (14×256×8 params), adding only ~112 FLOPs/item over linear.
Beats label-linear (0.8524) by capturing interactions; matches label-mlp16 (0.8591) at lower cost.
Failure: If dev accuracy ≤0.8524, interactions aren't predictive or K=8 is too small.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via low-rank embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Weights: int32 magic 0x464D5F31, d, K, C; float32 bias, linear[d*256], emb[d*256*K]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 256, 600000, 50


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Flattened indices: feature j, value v -> j*256 + v
    offsets = np.arange(d, dtype=np.int32) * 256
    idx = X.astype(np.int32) + offsets  # (n, d)

    linear = np.zeros(d * 256, dtype=np.float32)
    emb = (rng.normal(0, 0.01, (d * 256, K))).astype(np.float32)
    bias = np.float32(0.0)

    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_bias, v_bias = 0.0, 0.0

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = order[s:s + BATCH]
            if len(batch_idx) == 0:
                continue
            x_idx = idx[batch_idx]          # (B, d)
            y_batch = y[batch_idx]          # (B,)
            B = len(batch_idx)

            # Forward
            lin_part = linear[x_idx].sum(axis=1)                 # (B,)
            emb_batch = emb[x_idx]                                # (B, d, K)
            s_sum = emb_batch.sum(axis=1)                         # (B, K)
            sq_sum = (emb_batch ** 2).sum(axis=(1, 2))            # (B,)
            inter = 0.5 * ((s_sum ** 2).sum(axis=1) - sq_sum)     # (B,)
            logit = bias + lin_part + inter
            prob = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (prob - y_batch).astype(np.float32)      # (B,)

            # Gradient accumulators
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(emb)
            g_bias = grad_logit.mean()

            np.add.at(g_lin, x_idx.ravel(), np.repeat(grad_logit, d))
            grad_emb_batch = grad_logit[:, None, None] * (s_sum[:, None, :] - emb_batch)  # (B, d, K)
            np.add.at(g_emb, x_idx.ravel(), grad_emb_batch.reshape(-1, K))

            # L2
            g_lin += L2 * linear
            g_emb += L2 * emb

            # Adam update
            t += 1
            # Linear
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            m_hat = m_lin / (1 - 0.9 ** t)
            v_hat = v_lin / (1 - 0.999 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            # Embeddings
            m_emb = 0.9 * m_emb + 0.1 * g_emb
            v_emb = 0.999 * v_emb + 0.001 * g_emb * g_emb
            m_hat = m_emb / (1 - 0.9 ** t)
            v_hat = v_emb / (1 - 0.999 ** t)
            emb -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            # Bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            m_hat = m_bias / (1 - 0.9 ** t)
            v_hat = v_bias / (1 - 0.999 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x464D5F31  # "FM_1"
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (one per feature). Output: one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *emb = linear + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_sum = 0.0f;
        float s[64] = {0};
        float sq_sum[64] = {0};

        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            lin_sum += linear[idx];
            const float *e = emb + (long)idx * K;
            for (int dim = 0; dim < K; dim++) {
                float v = e[dim];
                s[dim] += v;
                sq_sum[dim] += v * v;
            }
        }

        float inter = 0.0f;
        for (int dim = 0; dim < K; dim++) {
            inter += s[dim] * s[dim] - sq_sum[dim];
        }
        inter *= 0.5f;

        float logit = bias + lin_sum + inter;
        unsigned char best = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```