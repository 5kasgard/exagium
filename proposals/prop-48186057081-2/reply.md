```hypothesis
Factorization Machine (FM) with embedding dimension 8 captures pairwise feature interactions efficiently. Adult data has known important crosses (education×occupation, marital×relationship) that linear models miss. FM adds only ~18K params (14×256×8 embeddings + 14×256 linear) and 91×8=728 mul-adds/item at inference. Expect dev accuracy ≥0.858 (beating label-linear 0.8524, approaching label-mlp16 0.8591) at <1000 Ir/item. Failure: accuracy ≤0.853 or Ir/item ≥2000.
```
```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D5442, d, K, C; float32 bias, linear[d*256], emb[d*256*K]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 400000, 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters: bias, linear[d*256], emb[d*256*K]
    bias = np.float32(0.0)
    linear = rng.normal(0, 0.01, (d * 256,)).astype(np.float32)
    emb = rng.normal(0, 0.01, (d * 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bsz = len(yb)

            # Forward
            lin_sum = bias + np.sum(linear[xb.ravel()].reshape(bsz, d), axis=1)
            # emb_sum per feature
            e = emb[xb.ravel()].reshape(bsz, d, K)  # [bsz, d, K]
            # pairwise dot products: sum_{i<j} <e_i, e_j>
            # = 0.5 * ( (sum e_i)^2 - sum e_i^2 )
            sum_e = np.sum(e, axis=1)  # [bsz, K]
            sum_e2 = np.sum(e * e, axis=1)  # [bsz, K]
            pair = 0.5 * np.sum(sum_e * sum_e - sum_e2, axis=1)  # [bsz]
            logits = lin_sum + pair
            probs = sigmoid(logits)
            grad = (probs - yb).astype(np.float32)  # [bsz]

            # Backward
            # bias
            g_bias = np.mean(grad)
            # linear
            g_lin = np.zeros_like(linear)
            np.add.at(g_lin, xb.ravel(), np.repeat(grad, d))
            g_lin /= bsz
            g_lin += L2 * linear
            # emb
            g_emb = np.zeros_like(emb)
            # For each sample, each feature j: grad * (sum_e - e_j)
            # sum_e shape [bsz, K], e shape [bsz, d, K]
            diff = (sum_e[:, None, :] - e)  # [bsz, d, K]
            grad_expanded = grad[:, None, None]  # [bsz, 1, 1]
            g_emb_flat = (grad_expanded * diff).reshape(-1, K)  # [bsz*d, K]
            np.add.at(g_emb, xb.ravel(), g_emb_flat)
            g_emb /= bsz
            g_emb += L2 * emb

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            m_hat_lin = m_lin / (1 - beta1 ** t)
            v_hat_lin = v_lin / (1 - beta2 ** t)
            linear -= LR * m_hat_lin / (np.sqrt(v_hat_lin) + eps)
            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            m_hat_emb = m_emb / (1 - beta1 ** t)
            v_hat_emb = v_emb / (1 - beta2 ** t)
            emb -= LR * m_hat_emb / (np.sqrt(v_hat_emb) + eps)

    # Pack weights: magic, d, K, C, bias, linear, emb
    out = struct.pack("<4i", 0x464D5442, d, K, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || d < 1 || d > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L + 4L * (long)d * 256 + 4L * (long)d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_e = malloc(sizeof(float) * K);
    float *e_j = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias;
        memset(sum_e, 0, sizeof(float) * K);

        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            score += linear[idx];
            const float *emb_j = emb + (long)idx * K;
            for (int kk = 0; kk < K; kk++) {
                float v = emb_j[kk];
                sum_e[kk] += v;
            }
        }

        float pair = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            pair += sum_e[kk] * sum_e[kk];
        }
        // subtract sum of squares
        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            const float *emb_j = emb + (long)idx * K;
            for (int kk = 0; kk < K; kk++) {
                float v = emb_j[kk];
                pair -= v * v;
            }
        }
        score += 0.5f * pair;

        float prob = 1.0f / (1.0f + expf(-score));
        unsigned char pred = prob > 0.5f ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```