```hypothesis
Family: label-fm (Factorization Machine). Adult income has strong pairwise feature interactions (e.g., education–occupation, marital-status–relationship). FM captures these via low-rank embeddings (k=8) while keeping inference O(d·k) per item. It should beat label-linear (0.8524) on dev accuracy and stay faster than label-mlp16. If dev accuracy ≤ 0.8524 or inference cost exceeds label-linear, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x464D4C31, d, k, C; float32 b0, linear[d][256], emb[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 8                 # embedding dimension
LR = 0.01             # Adam learning rate
L2 = 1e-4             # L2 regularization
BATCH = 256           # minibatch size
EPOCHS = 20           # training epochs
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    b0 = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_b0, v_b0 = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0

    idx = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(idx)
        for start in range(0, n, BATCH):
            batch_idx = idx[start:start + BATCH]
            xb = X[batch_idx]
            yb = y[batch_idx]
            bs = len(yb)

            # forward
            lin_term = np.zeros(bs, dtype=np.float32)
            sum_emb = np.zeros((bs, K), dtype=np.float32)
            sum_sq = np.zeros((bs, K), dtype=np.float32)
            for j in range(d):
                vals = xb[:, j]
                lin_term += linear[j, vals]
                e = emb[j, vals]                 # (bs, K)
                sum_emb += e
                sum_sq += e * e
            inter = 0.5 * np.sum(sum_emb * sum_emb - sum_sq, axis=1)
            score = b0 + lin_term + inter
            prob = sigmoid(score)

            # gradients
            grad_score = (prob - yb).astype(np.float32)   # (bs,)
            # b0
            g_b0 = np.mean(grad_score)
            # linear
            g_lin = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_lin[j], vals, grad_score)
            g_lin /= bs
            g_lin += L2 * linear
            # embeddings
            g_emb = np.zeros_like(emb)
            for j in range(d):
                vals = xb[:, j]
                # interaction gradient: grad_score * (sum_emb - emb_j)
                # sum_emb is (bs, K), emb_j is (bs, K)
                diff = sum_emb - emb[j, vals]   # (bs, K)
                g = grad_score[:, None] * diff  # (bs, K)
                np.add.at(g_emb[j], vals, g)
            g_emb /= bs
            g_emb += L2 * emb

            # Adam update
            t += 1
            # b0
            m_b0 = BETA1 * m_b0 + (1 - BETA1) * g_b0
            v_b0 = BETA2 * v_b0 + (1 - BETA2) * g_b0 * g_b0
            m_hat = m_b0 / (1 - BETA1 ** t)
            v_hat = v_b0 / (1 - BETA2 ** t)
            b0 -= LR * m_hat / (np.sqrt(v_hat) + EPS)
            # linear
            m_lin = BETA1 * m_lin + (1 - BETA1) * g_lin
            v_lin = BETA2 * v_lin + (1 - BETA2) * g_lin * g_lin
            m_hat = m_lin / (1 - BETA1 ** t)
            v_hat = v_lin / (1 - BETA2 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + EPS)
            # emb
            m_emb = BETA1 * m_emb + (1 - BETA1) * g_emb
            v_emb = BETA2 * v_emb + (1 - BETA2) * g_emb * g_emb
            m_hat = m_emb / (1 - BETA1 ** t)
            v_hat = v_emb / (1 - BETA2 ** t)
            emb -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # write weights
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", b0)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class (0 or 1). */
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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    int K = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    int C = wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24;
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16 + 4 + (long)d * 256 * 4 + (long)d * 256 * K * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(wb + 16);
    float b0 = *ptr++;
    float *linear = ptr; ptr += (long)d * 256;
    float *emb = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(K * sizeof(float));
    float *sum_sq = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = b0;
        memset(sum_emb, 0, K * sizeof(float));
        memset(sum_sq, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            score += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float val = e[u];
                sum_emb[u] += val;
                sum_sq[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < K; u++) inter += sum_emb[u] * sum_emb[u] - sum_sq[u];
        score += 0.5f * inter;

        float prob = 1.0f / (1.0f + expf(-score));
        unsigned char cls = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }

    free(wb); free(x); free(sum_emb); free(sum_sq);
    return 0;
}
```