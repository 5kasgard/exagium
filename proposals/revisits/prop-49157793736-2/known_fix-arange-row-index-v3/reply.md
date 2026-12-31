```hypothesis
Factorization Machine (FM) with embedding dimension 4. FMs model all pairwise feature interactions via low-rank embeddings, which are crucial for tabular data with categorical features. This should improve accuracy over the linear baseline (label-linear) while keeping inference cost low (O(d*k) per item). If it fails to beat label-linear, it suggests interactions are not beneficial here or the embedding dimension is too small.
```

```python
"""Factorization Machine for tabular classification (binary).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Format: int32 magic 0x464D0001, d, k, C; float32 bias, linear[d*256], emb[d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    # Initialize parameters
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    bias = np.float32(0.0)
    emb = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_linear, v_linear = np.zeros_like(linear), np.zeros_like(linear)
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx = np.arange(n)

    for epoch in range(epochs):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s + BATCH]
            xb = X[batch_idx]          # (B, d)
            yb = y[batch_idx]          # (B,)
            B = xb.shape[0]

            # Forward
            lin_part = bias + np.sum(linear[np.arange(d), xb.T], axis=0)  # (B,)
            emb_vals = emb[np.arange(d), xb.T]  # (d, B, K)
            emb_sum = np.sum(emb_vals, axis=0)  # (B, K)
            emb_sq_sum = np.sum(emb_vals ** 2, axis=0)
            interaction = 0.5 * np.sum(emb_sum ** 2 - emb_sq_sum, axis=1)
            logits = lin_part + interaction
            probs = sigmoid(logits)

            # Gradients
            grad_logits = (probs - yb).astype(np.float32)  # (B,)
            # Linear gradients
            grad_linear = np.zeros_like(linear)
            for j in range(d):
                np.add.at(grad_linear[j], xb[:, j], grad_logits)
            grad_linear /= B
            grad_linear += L2 * linear
            grad_bias = np.mean(grad_logits)

            # Embedding gradients
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                v = emb_vals[j]  # (B, K)
                # d(interaction)/d v = (emb_sum - v) * grad_logits[:, None]
                factor = (emb_sum - v) * grad_logits[:, None]  # (B, K)
                np.add.at(grad_emb[j], xb[:, j], factor)
            grad_emb /= B
            grad_emb += L2 * emb

            # Adam update
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # linear
            m_linear = beta1 * m_linear + (1 - beta1) * grad_linear
            v_linear = beta2 * v_linear + (1 - beta2) * (grad_linear * grad_linear)
            m_hat = m_linear / (1 - beta1 ** t)
            v_hat = v_linear / (1 - beta2 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * grad_bias
            v_bias = beta2 * v_bias + (1 - beta2) * (grad_bias * grad_bias)
            bias -= LR * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)
            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * grad_emb
            v_emb = beta2 * v_emb + (1 - beta2) * (grad_emb * grad_emb)
            m_hat_e = m_emb / (1 - beta1 ** t)
            v_hat_e = v_emb / (1 - beta2 ** t)
            emb -= LR * m_hat_e / (np.sqrt(v_hat_e) + eps)

    # Write weights
    magic = 0x464D0001
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += np.array([bias], dtype=np.float32).tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * K);
    float *emb_sq_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = bias[0];
        for (int j = 0; j < K; j++) { emb_sum[j] = 0.0f; emb_sq_sum[j] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float val = e[u];
                emb_sum[u] += val;
                emb_sq_sum[u] += val * val;
            }
        }

        float inter = 0.0f;
        for (int u = 0; u < K; u++) inter += emb_sum[u] * emb_sum[u] - emb_sq_sum[u];
        inter *= 0.5f;

        float logit = lin + inter;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(emb_sum); free(emb_sq_sum);
    return 0;
}
```