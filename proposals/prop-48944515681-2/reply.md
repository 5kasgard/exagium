```hypothesis
Family: label-fm (Factorization Machine). The Adult dataset mixes ordinal and categorical features where pairwise interactions (e.g., education × occupation) are predictive. A low-rank FM captures these with O(d·k) parameters (k=8) and O(d·k) inference cost, beating linear models while staying faster than trees/MLPs. If dev accuracy ≤ label-linear (0.8524), interactions are negligible or k too small.
```
```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, Adam. Exports: magic 0x464D3100, d, k, C, bias, linear[d][256], emb[d][256][k] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 256, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # params: bias, linear[d,256], emb[d,256,K]
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), np.float32)
    emb = (rng.uniform(-0.01, 0.01, (d, 256, K)) * math.sqrt(6.0 / (256 * K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward: score = bias + sum_j linear[j,x_j] + 0.5*sum_f((sum_j v_jf)^2 - sum_j v_jf^2)
            lin_part = bias + np.sum(linear[np.arange(d)[:, None], xb.T], axis=0)  # (bsz,)
            v_sum = np.sum(emb[np.arange(d)[:, None], xb.T], axis=0)  # (bsz, K)
            v_sq_sum = np.sum(emb[np.arange(d)[:, None], xb.T] ** 2, axis=0)  # (bsz, K)
            fm_part = 0.5 * np.sum(v_sum ** 2 - v_sq_sum, axis=1)
            score = lin_part + fm_part

            # gradient: dL/dscore = sigmoid(score) - y
            pred = 1.0 / (1.0 + np.exp(-score))
            g = (pred - yb).astype(np.float32)  # (bsz,)

            # bias grad
            g_bias = np.sum(g)

            # linear grad: for each (j, v), sum g over samples where x_j == v
            g_lin = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_lin[j], vals, g)

            # emb grad: for each factor f, d/dv_jf = g * (v_sum_f - v_jf)
            g_emb = np.zeros_like(emb)
            for j in range(d):
                vals = xb[:, j]
                v_jf = emb[j, vals]  # (bsz, K)
                # v_sum_f per sample per factor
                for f in range(K):
                    diff = v_sum[:, f] - v_jf[:, f]  # (bsz,)
                    grad = g * diff
                    np.add.at(g_emb[j, vals, f], np.arange(bsz), grad)

            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            bias -= LR * (m_bias / (1 - 0.9 ** t)) / (math.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            linear -= LR * (m_lin / (1 - 0.9 ** t)) / (np.sqrt(v_lin / (1 - 0.999 ** t)) + 1e-8)
            # emb
            m_emb = 0.9 * m_emb + 0.1 * g_emb
            v_emb = 0.999 * v_emb + 0.001 * g_emb * g_emb
            emb -= LR * (m_emb / (1 - 0.9 ** t)) / (np.sqrt(v_emb / (1 - 0.999 ** t)) + 1e-8)

            # L2 regularization (weight decay)
            linear *= 1 - LR * L2
            emb *= 1 - LR * L2

    # pack weights: magic, d, K, C, bias, linear[d*256], emb[d*256*K]
    out = struct.pack("<4if", 0x464D3100, d, K, C, bias)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (0 or 1). */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D3100) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24);
    int K = (int32_t)(wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24);
    int C = (int32_t)(wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24);
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    float bias = *(float*)(wb + 16);
    const float *linear = (const float*)(wb + 20);
    const float *emb = linear + (long)d * 256;
    long expected = 20 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias;
        for (int f = 0; f < K; f++) v_sum[f] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) v_sum[f] += e[f];
        }

        float fm = 0.0f;
        for (int f = 0; f < K; f++) {
            float e_sq_sum = 0.0f;
            for (int j = 0; j < d; j++) {
                unsigned char v = xi[j];
                float ev = emb[((long)j * 256 + v) * K + f];
                e_sq_sum += ev * ev;
            }
            fm += v_sum[f] * v_sum[f] - e_sq_sum;
        }
        score += 0.5f * fm;

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(v_sum);
    return 0;
}
```