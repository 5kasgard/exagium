```hypothesis
Family: label-fm (factorization machine with shared embeddings). It models pairwise feature interactions via low-rank embeddings (k=8), which are crucial for tabular data like Adult where feature combinations (e.g., education×occupation) are predictive. Binary logistic loss with Adam and L2 regularization. Expected to beat label-linear (0.8524) by capturing interactions, with similar inference cost O(d*k) ~ 14*8=112 ops per item. If dev accuracy ≤ 0.8524, interactions don't help or rank is insufficient.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 8  # embedding dimension

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "Binary classification only"

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters: bias, linear[d, 256], embed[d, 256, K]
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    embed = (rng.uniform(-0.01, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(embed)
    v_emb = np.zeros_like(embed)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            if len(idx) == 0:
                continue
            xb = X[idx]
            yb = y[idx]
            bs = len(idx)

            # Forward
            linear_sum = bias + np.sum(linear[np.arange(d), xb.T], axis=0)  # (bs,)
            embed_sum = np.sum(embed[np.arange(d), xb.T], axis=0)  # (bs, K)
            embed_sq_sum = np.sum(embed[np.arange(d), xb.T]**2, axis=0)  # (bs, K)
            interaction = 0.5 * np.sum(embed_sum**2 - embed_sq_sum, axis=1)  # (bs,)
            score = linear_sum + interaction
            sigmoid = 1.0 / (1.0 + np.exp(-score))
            # Loss (binary cross-entropy)
            loss = -np.mean(yb * np.log(sigmoid + 1e-12) + (1 - yb) * np.log(1 - sigmoid + 1e-12))

            # Gradients
            d_score = (sigmoid - yb) / bs  # (bs,)
            # bias gradient
            g_bias = np.sum(d_score)
            # linear gradients: for each feature j, value v, add d_score[i]
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(embed)
            for j in range(d):
                vals = xb[:, j]
                # linear gradient
                np.add.at(g_lin[j], vals, d_score)
                # embed gradient: d_score[i] * (embed_sum[i] - embed[j, vals[i]])
                diff = embed_sum - embed[j, vals]  # (bs, K)
                grad_emb = d_score[:, None] * diff  # (bs, K)
                np.add.at(g_emb[j], vals, grad_emb)

            # L2 regularization gradients
            g_lin += L2 * linear
            g_emb += L2 * embed

            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            m_bias_hat = m_bias / (1 - 0.9**t)
            v_bias_hat = v_bias / (1 - 0.999**t)
            bias -= LR * m_bias_hat / (np.sqrt(v_bias_hat) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            m_lin_hat = m_lin / (1 - 0.9**t)
            v_lin_hat = v_lin / (1 - 0.999**t)
            linear -= LR * m_lin_hat / (np.sqrt(v_lin_hat) + 1e-8)
            # embed
            m_emb = 0.9 * m_emb + 0.1 * g_emb
            v_emb = 0.999 * v_emb + 0.001 * g_emb * g_emb
            m_emb_hat = m_emb / (1 - 0.9**t)
            v_emb_hat = v_emb / (1 - 0.999**t)
            embed -= LR * m_emb_hat / (np.sqrt(v_emb_hat) + 1e-8)

    # Write weights
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<3i", magic, d, K)
    out += np.array([bias], dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (binary) for label tasks: ./infer weights.bin in.rec N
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
    uint32_t k = buf[*pos] | (buf[*pos+1] << 8) | (buf[*pos+2] << 16) | ((uint32_t)buf[*pos+3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8) & 255, (k>>16) & 255, (k>>24) & 255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hd[1];
    int K = hd[2];
    if (d <= 0 || K <= 0 || d > 256 || K > 256) { fprintf(stderr, "bad weights: invalid d or K\n"); return 3; }
    long expected = 12 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights: size mismatch (got %ld, expected %ld)\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 3);
    const float *linear = bias + 1;
    const float *embed = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *embed_sum = (float *)malloc(sizeof(float) * K);
    float *embed_sq_sum = (float *)malloc(sizeof(float) * K);
    if (!embed_sum || !embed_sq_sum) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias[0];
        memset(embed_sum, 0, sizeof(float) * K);
        memset(embed_sq_sum, 0, sizeof(float) * K);

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            long lin_idx = (long)j * 256 + v;
            score += linear[lin_idx];
            long emb_base = ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float e = embed[emb_base + f];
                embed_sum[f] += e;
                embed_sq_sum[f] += e * e;
            }
        }
        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            interaction += embed_sum[f] * embed_sum[f] - embed_sq_sum[f];
        }
        score += 0.5f * interaction;

        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }

    free(embed_sum);
    free(embed_sq_sum);
    return 0;
}
```