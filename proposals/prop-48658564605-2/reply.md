```hypothesis
A factorization machine (FM) with rank-4 embeddings adds pairwise feature interactions to a linear model, capturing combinations like education×occupation that are predictive for income. It stays fast (O(d·k) per item, k=4) and deterministic. If dev accuracy ≤ 0.8524 (label-linear) or inference cost ≥ 2325 Ir/item (label-mlp16), the approach does not meet its goal.
```

```python
"""Factorization Machine for tabular label tasks: FM with rank-k embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D3130, d, k, C; float32 bias, linear[d*256], emb[d*256*k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 256
SAMPLES = 600000
MAX_EPOCHS = 100
K = 4  # embedding rank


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
    n, d = X.shape
    C = card["classes"]
    assert C == 2, "FM binary only"

    rng = np.random.default_rng(SEED)

    # Parameters: bias (1), linear (d,256), emb (d,256,K)
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(emb)
    v_emb = np.zeros_like(emb)
    t = 0

    # Initial bias from class balance
    p = y.mean()
    if p > 0 and p < 1:
        bias = np.float32(math.log(p / (1 - p)))

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bsz = len(yb)

            # Forward
            # linear part
            lin_scores = bias + np.sum(linear[np.arange(d)[:, None], xb.T], axis=0)  # (bsz,)
            # interaction part
            # sum_v = sum_j v_{j, x_j}  (bsz, K)
            sum_v = np.zeros((bsz, K), dtype=np.float32)
            sum_v2 = np.zeros((bsz, K), dtype=np.float32)
            for j in range(d):
                v = emb[j, xb[:, j]]  # (bsz, K)
                sum_v += v
                sum_v2 += v * v
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)  # (bsz,)
            scores = lin_scores + inter  # (bsz,)
            probs = sigmoid(scores)
            grad = (probs - yb).astype(np.float32)  # (bsz,)

            # Backward
            # bias
            g_bias = grad.mean()
            # linear
            g_lin = np.zeros_like(linear)
            for j in range(d):
                np.add.at(g_lin[j], xb[:, j], grad)
            g_lin /= bsz
            g_lin += L2 * linear
            # emb
            g_emb = np.zeros_like(emb)
            for j in range(d):
                v = emb[j, xb[:, j]]  # (bsz, K)
                # grad for v: grad[:, None] * (sum_v - v)
                gv = grad[:, None] * (sum_v - v)
                np.add.at(g_emb[j], xb[:, j], gv)
            g_emb /= bsz
            g_emb += L2 * emb

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * (g_bias * g_bias)
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * (g_lin * g_lin)
            m_hat_lin = m_lin / (1 - beta1 ** t)
            v_hat_lin = v_lin / (1 - beta2 ** t)
            linear -= LR * m_hat_lin / (np.sqrt(v_hat_lin) + eps)

            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * (g_emb * g_emb)
            m_hat_emb = m_emb / (1 - beta1 ** t)
            v_hat_emb = v_emb / (1 - beta2 ** t)
            emb -= LR * m_hat_emb / (np.sqrt(v_hat_emb) + eps)

    # Pack weights: magic, d, K, C, bias, linear (d*256), emb (d*256*K)
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || d < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = (float *)malloc(sizeof(float) * K);
    float *sum_v2 = (float *)malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias;
        for (int l = 0; l < K; l++) { sum_v[l] = 0.0f; sum_v2[l] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * K;
            for (int l = 0; l < K; l++) {
                float ev = e[l];
                sum_v[l] += ev;
                sum_v2[l] += ev * ev;
            }
        }
        for (int l = 0; l < K; l++) {
            score += 0.5f * (sum_v[l] * sum_v[l] - sum_v2[l]);
        }

        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```