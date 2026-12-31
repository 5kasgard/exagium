```hypothesis
Family: label-fm (Factorization Machine of order 2). It models all pairwise feature interactions via low-rank embeddings (dimension 8), which is known to excel on tabular data like Adult. Training uses deterministic Adam on logistic loss. Inference is O(d*k) per item (d=14, k=8), so it should be faster than label-gbdt and competitive with label-linear. If it fails to beat label-linear (0.8524 accuracy), it suggests pairwise interactions are insufficient or the embedding dimension is too small.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
K = 8                 # embedding dimension
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 14
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Model parameters
    global_bias = np.float32(0.0)
    feature_bias = np.zeros((d, 256), dtype=np.float32)
    embeddings = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_gb, v_gb = np.float32(0.0), np.float32(0.0)
    m_fb, v_fb = np.zeros_like(feature_bias), np.zeros_like(feature_bias)
    m_emb, v_emb = np.zeros_like(embeddings), np.zeros_like(embeddings)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            bsize = xb.shape[0]

            # Gather embeddings and biases for the batch
            # emb: (b, d, K), fb: (b, d)
            emb = embeddings[np.arange(d), xb.T].transpose(1, 0, 2)   # (b, d, K)
            fb = feature_bias[np.arange(d), xb.T].T                   # (b, d)

            # Forward
            sum_emb = emb.sum(axis=1)                 # (b, K)
            sum_emb_sq = (emb * emb).sum(axis=1)      # (b, K)
            interaction = 0.5 * ((sum_emb * sum_emb) - sum_emb_sq).sum(axis=1)  # (b,)
            linear = global_bias + fb.sum(axis=1)     # (b,)
            logit = linear + interaction
            sig = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (sig - yb).astype(np.float32)  # (b,)

            # Gradients
            # global_bias
            g_gb = grad_logit.mean()
            # feature_bias: scatter_add grad_logit per feature per value
            g_fb = np.zeros_like(feature_bias)
            for j in range(d):
                np.add.at(g_fb[j], xb[:, j], grad_logit)
            g_fb /= bsize
            # embeddings: for each feature j, grad = grad_logit[:,None] * (sum_emb - emb[:,j,:])
            g_emb = np.zeros_like(embeddings)
            for j in range(d):
                diff = sum_emb - emb[:, j, :]          # (b, K)
                g = grad_logit[:, None] * diff         # (b, K)
                np.add.at(g_emb[j], xb[:, j], g)
            g_emb /= bsize

            # L2 regularization
            g_gb += L2 * global_bias
            g_fb += L2 * feature_bias
            g_emb += L2 * embeddings

            # Adam update
            t += 1
            # global_bias
            m_gb = beta1 * m_gb + (1 - beta1) * g_gb
            v_gb = beta2 * v_gb + (1 - beta2) * g_gb * g_gb
            m_hat = m_gb / (1 - beta1 ** t)
            v_hat = v_gb / (1 - beta2 ** t)
            global_bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # feature_bias
            m_fb = beta1 * m_fb + (1 - beta1) * g_fb
            v_fb = beta2 * v_fb + (1 - beta2) * g_fb * g_fb
            m_hat = m_fb / (1 - beta1 ** t)
            v_hat = v_fb / (1 - beta2 ** t)
            feature_bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # embeddings
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            embeddings -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    # Magic: 0x464D3130 ("FM10")
    # int32: d, K, C
    # float32: global_bias, feature_bias[d*256], embeddings[d*256*K]
    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([global_bias], dtype=np.float32).tobytes()
    out += feature_bias.astype(np.float32).tobytes()
    out += embeddings.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3130) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected size: 16 (header) + 4 (global_bias) + 4*d*256 (feature_bias) + 4*d*256*K (embeddings)
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 16);
    float global_bias = ptr[0];
    float *feature_bias = ptr + 1;
    float *embeddings = feature_bias + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_emb[K], sum_emb_sq[K];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        float linear = global_bias;
        for (int j = 0; j < d; j++) linear += feature_bias[j * 256 + xi[j]];

        // Interaction part
        for (int kk = 0; kk < K; kk++) { sum_emb[kk] = 0.0f; sum_emb_sq[kk] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *emb = embeddings + (j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) {
                float v = emb[kk];
                sum_emb[kk] += v;
                sum_emb_sq[kk] += v * v;
            }
        }
        float interaction = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            interaction += 0.5f * (sum_emb[kk] * sum_emb[kk] - sum_emb_sq[kk]);
        }

        float logit = linear + interaction;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```