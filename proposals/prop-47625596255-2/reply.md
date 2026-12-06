```hypothesis
Family: label-fm (factorization machine with low-rank embeddings per feature value).
Why: Adult has 14 mixed ordinal/categorical columns quantized to 256 bins each. A factorization machine models all pairwise interactions via a low-rank dot product, capturing non-linear effects that a linear model misses, while staying much smaller and faster than GBDT. With embedding rank 8, the model has ~360k parameters, fits in cache, and inference is a few hundred FLOPs per item.
Failure signal: If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-linear by >2x, the interaction hypothesis is wrong for this quantization.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D0001, d, k; float32 bias, linear[d][256], embed[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
EMBED_DIM = 8
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    k = EMBED_DIM
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, k))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d) uint8
            yb = y[idx]          # (B,) int64
            B = xb.shape[0]

            # Forward
            lin_sum = np.zeros(B, dtype=np.float32)
            sum_emb = np.zeros((B, k), dtype=np.float32)
            sum_emb_sq = np.zeros((B, k), dtype=np.float32)

            for j in range(d):
                vals = xb[:, j]
                lin_sum += linear[j, vals]
                emb_j = embed[j, vals]          # (B, k)
                sum_emb += emb_j
                sum_emb_sq += emb_j * emb_j

            interaction = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
            logits = bias + lin_sum + interaction

            # Stable sigmoid cross-entropy gradient
            # dlogits = sigmoid(logits) - y
            # Use: sigmoid(z) = 1/(1+exp(-z)); compute via exp(-abs) for stability
            # But simpler: dlogits = 1/(1+exp(-logits)) - y
            # We'll compute prob = 1/(1+exp(-logits))
            prob = 1.0 / (1.0 + np.exp(-logits))
            dlogits = prob - yb.astype(np.float32)   # (B,)

            # Gradients
            dbias = np.mean(dlogits)
            dlin_sum = dlogits                       # (B,)
            dinter = dlogits                         # (B,)

            # Accumulate gradients for linear and embed
            grad_lin = np.zeros_like(linear)
            grad_emb = np.zeros_like(embed)

            # For each feature
            for j in range(d):
                vals = xb[:, j]
                # linear gradient
                np.add.at(grad_lin[j], vals, dlin_sum)
                # embedding gradient: dinter * (sum_emb - emb_j)
                emb_j = embed[j, vals]          # (B, k)
                # sum_emb is (B, k), same for all features
                diff = sum_emb - emb_j          # (B, k)
                # Multiply by dinter[:, None]
                g = dinter[:, None] * diff      # (B, k)
                np.add.at(grad_emb[j], vals, g)

            # L2 regularization
            grad_lin += L2 * linear
            grad_emb += L2 * embed

            # Adam update
            t += 1
            # bias
            m_bias = BETA1 * m_bias + (1 - BETA1) * dbias
            v_bias = BETA2 * v_bias + (1 - BETA2) * (dbias * dbias)
            m_hat = m_bias / (1 - BETA1 ** t)
            v_hat = v_bias / (1 - BETA2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + EPS)

            # linear
            m_lin = BETA1 * m_lin + (1 - BETA1) * grad_lin
            v_lin = BETA2 * v_lin + (1 - BETA2) * (grad_lin * grad_lin)
            m_hat_lin = m_lin / (1 - BETA1 ** t)
            v_hat_lin = v_lin / (1 - BETA2 ** t)
            linear -= LR * m_hat_lin / (np.sqrt(v_hat_lin) + EPS)

            # embed
            m_emb = BETA1 * m_emb + (1 - BETA1) * grad_emb
            v_emb = BETA2 * v_emb + (1 - BETA2) * (grad_emb * grad_emb)
            m_hat_emb = m_emb / (1 - BETA1 ** t)
            v_hat_emb = v_emb / (1 - BETA2 ** t)
            embed -= LR * m_hat_emb / (np.sqrt(v_hat_emb) + EPS)

    # Write weights.bin
    # Format: int32 magic, d, k; float32 bias; float32 linear[d*256]; float32 embed[d*256*k]
    magic = 0x464D0001
    out = struct.pack("<3i", magic, d, k)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (feature values 0..255). Output: one byte class (0/1). */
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
    if (nw < 12 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2];
    if (d <= 0 || d > 256 || k <= 0 || k > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 12 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 3);
    float bias = p[0];
    const float *linear = p + 1;
    const float *embed = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = calloc(k, sizeof(float));
    float *sum_emb_sq = calloc(k, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t reclen; const unsigned char *xi = next_rec(x, nx, &pos, &reclen);
        if ((int)reclen != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, reclen, d); return 3; }

        float lin_sum = bias;
        memset(sum_emb, 0, k * sizeof(float));
        memset(sum_emb_sq, 0, k * sizeof(float));

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin_sum += linear[(long)j * 256 + v];
            const float *e = embed + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float val = e[f];
                sum_emb[f] += val;
                sum_emb_sq[f] += val * val;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < k; f++) {
            float se = sum_emb[f];
            interaction += se * se - sum_emb_sq[f];
        }
        interaction *= 0.5f;

        float score = lin_sum + interaction;
        float prob = 1.0f / (1.0f + expf(-score));
        unsigned char cls = (prob >= 0.5f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }

    free(sum_emb); free(sum_emb_sq);
    return 0;
}
```