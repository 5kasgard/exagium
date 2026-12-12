```hypothesis
Factorization Machine (FM) with rank-8 embeddings: all 14 features are already 0–255 indices (ordinals pre-binned, categoricals as indices), so a single embedding table per feature captures pairwise interactions via dot products. Logistic loss with Adam (lr=0.01, L2=1e-4) on the full train set. Adds ~14×256×8 ≈ 28K params over linear; inference is 14 embedding lookups + two vector sums + one dot product (~120 FLOPs/item). Expect dev accuracy >0.855 at <1500 Ir/item. Failure: if accuracy ≤0.852 or Ir/item ≥2000.
```
```python
"""Factorization Machine for tabular label tasks with 0-255 feature indices.
python3 -s -P train.py card.json train.in train.key weights.bin
Exports: magic 0x464D3100, d, k, C; float32 bias, linear[d][256], embed[d][256][k] (k=8)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 200000, 50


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
    assert C == 2, "FM binary only"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # params: bias, linear[d,256], embed[d,256,k]
    bias = np.float32(0.0)
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    embed = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # [B, d]
            yb = y[idx]          # [B]
            B = len(yb)

            # Forward: bias + sum_j linear[j, x_j] + 0.5*(||sum v_j||^2 - sum ||v_j||^2)
            lin_part = bias + np.sum(linear[np.arange(d)[:, None], xb.T], axis=0)  # [B]
            v_sum = np.sum(embed[np.arange(d)[:, None], xb.T], axis=0)             # [B, k]
            v_sq_sum = np.sum(embed[np.arange(d)[:, None], xb.T] ** 2, axis=0)     # [B, k]
            fm_part = 0.5 * np.sum(v_sum ** 2 - v_sq_sum, axis=1)                  # [B]
            logits = lin_part + fm_part
            probs = sigmoid(logits)

            # Gradients: dL/dlogit = prob - y
            grad_logit = (probs - yb).astype(np.float32)  # [B]

            # Bias grad
            g_bias = np.mean(grad_logit)

            # Linear grads: for each feature j, value v, add grad_logit[b] to linear[j,v]
            g_lin = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_lin[j], vals, grad_logit)
            g_lin /= B

            # Embed grads: for each feature j, value v, add grad_logit[b] * (v_sum[b] - embed[j,v]) to embed[j,v]
            g_emb = np.zeros_like(embed)
            for j in range(d):
                vals = xb[:, j]
                # v_sum_minus_emb = v_sum - embed[j, vals]  # [B, k]
                # np.add.at(g_emb[j], vals, grad_logit[:, None] * v_sum_minus_emb)
                # Vectorized per feature:
                for b in range(B):
                    v = vals[b]
                    g_emb[j, v] += grad_logit[b] * (v_sum[b] - embed[j, v])
            g_emb /= B

            # L2 regularization
            g_lin += L2 * linear
            g_emb += L2 * embed

            # Adam updates
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= LR * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            linear -= LR * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)
            # embed
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            embed -= LR * (m_emb / (1 - beta1 ** t)) / (np.sqrt(v_emb / (1 - beta2 ** t)) + eps)

    # Pack weights: magic, d, k, C; bias; linear[d][256]; embed[d][256][k]
    out = struct.pack("<4i", 0x464D3100, d, K, C)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (0-255 each). Output: 1 byte class (0 or 1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 16);
    float bias = p[0];
    const float *linear = p + 1;
    const float *embed = linear + (size_t)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias;
        for (int j = 0; j < K; j++) v_sum[j] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += linear[(size_t)j * 256 + v];
            const float *e = embed + ((size_t)j * 256 + v) * K;
            for (int u = 0; u < K; u++) v_sum[u] += e[u];
        }

        float v_sq_sum = 0.0f, sum_sq = 0.0f;
        for (int u = 0; u < K; u++) {
            float v = v_sum[u];
            v_sq_sum += v * v;
            // sum of squares of embeddings for active features
            // we need to subtract sum(||e_j||^2) per feature
            // but we can accumulate per feature in the loop above
        }
        // Recompute sum of ||e_j||^2
        sum_sq = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *e = embed + ((size_t)j * 256 + v) * K;
            for (int u = 0; u < K; u++) sum_sq += e[u] * e[u];
        }
        logit += 0.5f * (v_sq_sum - sum_sq);

        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = prob > 0.5f ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```