```hypothesis
Family: label-fm (factorization machine with per-field embeddings). Adult has 14 mixed ordinal/categorical fields; FM captures pairwise interactions via low-rank embeddings, improving over linear models while staying lightweight. If dev accuracy ≤ label-linear (0.8524) or inference cost exceeds label-linear by >2×, the approach fails.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Each of d fields has 256 possible values; learns a linear
weight and a K-dim embedding per value. Logit = bias + Σ linear_i[x_i] + ½(‖Σ emb_i[x_i]‖² - Σ ‖emb_i[x_i]‖²).
Adam lr=1e-2, L2=1e-4, batch=256, epochs=min(20, ceil(200000/n)). Exports: magic 0x464D4C31, d, K, C; float32
bias, linear[d][256], emb[d][256][K]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 200000, 20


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
    assert C == 2, "binary only"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # parameters
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    emb = (rng.uniform(-0.01, 0.01, (d, 256, K)) * np.float32(1.0)).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(emb)
    v_emb = np.zeros_like(emb)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            bsz = len(idx)

            # forward
            lin_part = linear[np.arange(d), xb.T].sum(axis=0)  # (b,)
            # embeddings sum
            emb_vals = emb[np.arange(d), xb.T]  # (d, b, K)
            S = emb_vals.sum(axis=0)            # (b, K)
            sum_sq = (emb_vals * emb_vals).sum(axis=(0, 2))  # (b,)
            S_sq = (S * S).sum(axis=1)          # (b,)
            fm_part = 0.5 * (S_sq - sum_sq)     # (b,)
            logits = bias + lin_part + fm_part  # (b,)

            # loss gradient w.r.t logits: sigmoid(logit) - y
            sig = 1.0 / (1.0 + np.exp(-logits))
            g = sig - yb.astype(np.float32)     # (b,)

            # gradients
            g_bias = g.mean()
            # linear gradients: for each feature i, value v, count how many times it appears in batch weighted by g
            grad_lin = np.zeros_like(linear)
            for i in range(d):
                vals = xb[:, i]
                np.add.at(grad_lin[i], vals, g)
            grad_lin /= bsz
            grad_lin += 2 * L2 * linear

            # embedding gradients
            grad_emb = np.zeros_like(emb)
            for i in range(d):
                vals = xb[:, i]
                # for each sample, gradient for emb[i, vals[j]] is g[j] * (S[j] - emb[i, vals[j]])
                # vectorized: we can accumulate per (i, v)
                for j in range(bsz):
                    v = vals[j]
                    grad_emb[i, v] += g[j] * (S[j] - emb[i, v])
            grad_emb /= bsz
            grad_emb += 2 * L2 * emb

            # Adam updates
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * grad_lin
            v_lin = beta2 * v_lin + (1 - beta2) * grad_lin * grad_lin
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * grad_emb
            v_emb = beta2 * v_emb + (1 - beta2) * grad_emb * grad_emb
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            emb -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += linear.astype(np.float32).tobytes()
    out += emb.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0/1). Weights format:
 *   int32 magic=0x464D4C31, d, K, C; float32 bias; float32 linear[d][256]; float32 emb[d][256][K].
 * Logit = bias + Σ linear[i][x_i] + ½(‖Σ emb_i[x_i]‖² - Σ ‖emb_i[x_i]‖²). Class 1 if logit>0 else 0. */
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
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = *p++;
    const float *linear = p; p += d * 256;
    const float *emb = p;  // size d*256*K

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * K);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias;
        memset(S, 0, sizeof(float) * K);
        float sum_sq = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += linear[j * 256 + v];
            const float *e = emb + (j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float ev = e[kk];
                S[kk] += ev;
                sum_sq += ev * ev;
            }
        }
        float S_sq = 0.0f;
        for (int kk = 0; kk < K; kk++) S_sq += S[kk] * S[kk];
        logit += 0.5f * (S_sq - sum_sq);

        out_byte = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```