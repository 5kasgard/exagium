```hypothesis
Family: label-fm (Factorization Machine with 2-way interactions). Adult income depends on feature pairs (e.g., education×occupation, marital-status×relationship) that linear models miss. A degree-2 FM with k=8 embeddings per (feature,value) pair captures these in ~129 KB with O(d·k) inference. If dev accuracy ≤ 0.8524 (label-linear), the hypothesis fails.
```
```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    n_emb = d * 256
    bias = np.float32(0.0)
    linear = np.zeros(n_emb, dtype=np.float32)
    emb = (rng.normal(0, 0.01, (n_emb, K))).astype(np.float32)

    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            yy = 2.0 * yb - 1.0

            lin_part = np.full(len(yb), bias, dtype=np.float32)
            for j in range(d):
                lin_part += linear[j * 256 + xb[:, j]]

            sum_v = np.zeros((len(yb), K), dtype=np.float32)
            sum_v2 = np.zeros((len(yb), K), dtype=np.float32)
            for j in range(d):
                v = emb[j * 256 + xb[:, j]]
                sum_v += v
                sum_v2 += v * v
            inter_part = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)

            logit = lin_part + inter_part
            y_logit = yy * logit
            sig = 1.0 / (1.0 + np.exp(-y_logit))
            grad = -yy * (1.0 - sig)

            dbias = np.mean(grad)

            dlinear = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                for b in range(len(yb)):
                    dlinear[j * 256 + vals[b]] += grad[b]
            dlinear /= len(yb)

            demb = np.zeros_like(emb)
            for j in range(d):
                vals = xb[:, j]
                v = emb[j * 256 + vals]
                coeff = grad[:, None] * (sum_v - v)
                for b in range(len(yb)):
                    demb[j * 256 + vals[b]] += coeff[b]
            demb /= len(yb)

            dlinear += L2 * linear
            demb += L2 * emb

            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8

            m_bias = beta1 * m_bias + (1 - beta1) * dbias
            v_bias = beta2 * v_bias + (1 - beta2) * dbias * dbias
            bias -= LR * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)

            m_lin = beta1 * m_lin + (1 - beta1) * dlinear
            v_lin = beta2 * v_lin + (1 - beta2) * dlinear * dlinear
            linear -= LR * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)

            m_emb = beta1 * m_emb + (1 - beta1) * demb
            v_emb = beta2 * v_emb + (1 - beta2) * demb * demb
            emb -= LR * (m_emb / (1 - beta1 ** t)) / (np.sqrt(v_emb / (1 - beta2 ** t)) + eps)

    magic = 0x464D3100
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad weights params\n"); return 3; }
    long n_emb = (long)d * 256;
    long expected = 16 + 4L * (1 + n_emb + n_emb * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *emb = p + 1 + n_emb;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias;
        for (int j = 0; j < d; j++)
            logit += linear[j * 256 + xi[j]];

        for (int kk = 0; kk < K; kk++) {
            sum_v[kk] = 0.0f;
            sum_v2[kk] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            const float *v = emb + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = v[kk];
                sum_v[kk] += val;
                sum_v2[kk] += val * val;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++)
            inter += sum_v[kk] * sum_v[kk] - sum_v2[kk];
        logit += 0.5f * inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(sum_v);
    free(sum_v2);
    return 0;
}
```