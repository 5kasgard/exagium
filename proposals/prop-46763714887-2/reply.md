```hypothesis
Family: label-fm (Factorization Machine with rank-4 embeddings on raw byte features).
Why: The Adult task has 14 byte features with mixed ordinal/categorical types. Linear models miss pairwise interactions; GBDT/MLP are costlier. FM captures all pairwise interactions in O(d*k) space/time (d=14, k=4) by learning an embedding per feature value. This should beat label-linear (0.8524) at similar cost (~1k Ir/item). If dev accuracy ≤0.8524, interactions don't help or rank is too small.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: magic 0x464D3130, int32 d,k,C; float32 bias, linear[d][256], emb[d][256][k]."""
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
    assert C == 2, "FM binary only"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx_all = np.arange(n)
    b_idx, j_idx = np.indices((BATCH, d))  # will be sliced per batch

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            B = len(idx)
            xb = X[idx]          # [B, d]
            yb = y[idx]          # [B]

            # Gather embeddings and linear weights for this batch
            # emb_batch: [B, d, K], lin_batch: [B, d]
            emb_batch = emb[np.arange(d)[None, :], xb, :]      # advanced indexing
            lin_batch = linear[np.arange(d)[None, :], xb]

            emb_sum = emb_batch.sum(axis=1)           # [B, K]
            emb_sq_sum = (emb_batch * emb_batch).sum(axis=1)
            lin_sum = lin_batch.sum(axis=1)           # [B]

            interaction = 0.5 * ((emb_sum * emb_sum - emb_sq_sum).sum(axis=1))
            logit = bias + lin_sum + interaction      # [B]

            # BCE gradient: dL/dlogit = sigmoid(logit) - y
            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = p - yb                       # [B]

            # Gradients
            g_bias = grad_logit.mean()
            g_lin = grad_logit[:, None]               # [B, 1] broadcasts to [B, d]
            g_emb_sum = grad_logit[:, None] * emb_sum # [B, K]
            # dL/demb_batch = grad_logit * (emb_sum - emb_batch)
            g_emb_batch = grad_logit[:, None, None] * (emb_sum[:, None, :] - emb_batch)  # [B, d, K]

            # Scatter-add into parameter gradients
            glin = np.zeros_like(linear)
            gemb = np.zeros_like(emb)
            np.add.at(glin, (np.arange(d)[None, :], xb), g_lin[:B])
            np.add.at(gemb, (np.arange(d)[None, :, None], xb[:, :, None], np.arange(K)[None, None, :]), g_emb_batch[:B])

            # L2
            glin += L2 * linear
            gemb += L2 * emb

            # Adam updates
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            bias -= LR * (m_bias / (1 - 0.9 ** t)) / (math.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * glin
            v_lin = 0.999 * v_lin + 0.001 * glin * glin
            linear -= LR * (m_lin / (1 - 0.9 ** t)) / (np.sqrt(v_lin / (1 - 0.999 ** t)) + 1e-8)
            # emb
            m_emb = 0.9 * m_emb + 0.1 * gemb
            v_emb = 0.999 * v_emb + 0.001 * gemb * gemb
            emb -= LR * (m_emb / (1 - 0.9 ** t)) / (np.sqrt(v_emb / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Weights: magic 0x464D3130, int32 d,k,C; float32 bias, linear[d][256], emb[d][256][k]. */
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
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = (float *)malloc(sizeof(float) * K);
    float *emb_sq_sum = (float *)malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_sum = 0.0f;
        for (int f = 0; f < K; f++) { emb_sum[f] = 0.0f; emb_sq_sum[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin_sum += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = e[f];
                emb_sum[f] += val;
                emb_sq_sum[f] += val * val;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            interaction += 0.5f * (emb_sum[f] * emb_sum[f] - emb_sq_sum[f]);
        }
        float logit = bias + lin_sum + interaction;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```