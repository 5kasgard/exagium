```hypothesis
Factorization Machine (rank-8) captures pairwise feature interactions (e.g., education×occupation, marital-status×relationship) that linear models miss, while staying ~100x cheaper than GBDT. The per-byte lookup tables generalize label-linear's export format. If dev accuracy ≤ 0.8524 (label-linear), interactions don't help here.
```
```python
"""Factorization Machine for tabular label tasks with per-byte lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Magic 0x464D3130, d, k, C; float32 bias[C], linear[C][d*256], factor[C][d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 600000, 100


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
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters per class: bias, linear[d*256], factor[d*256*K]
    bias = np.zeros(C, np.float32)
    linear = (rng.uniform(-0.01, 0.01, (C, d * 256)) * 0.0).astype(np.float32)  # zero init for linear
    factor = (rng.uniform(-0.01, 0.01, (C, d * 256, K)) * math.sqrt(1.0 / K)).astype(np.float32)

    params = [bias, linear, factor]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = len(yb)

            # Forward: scores [m, C]
            scores = np.zeros((m, C), np.float32)
            for c in range(C):
                scores[:, c] = bias[c]
                # Linear term
                for j in range(d):
                    scores[:, c] += linear[c, j * 256 + xb[:, j]]
                # Interaction term: 0.5 * sum_f ( (sum_j v_f)^2 - sum_j v_f^2 )
                sum_v = np.zeros((m, K), np.float32)
                sum_v2 = np.zeros((m, K), np.float32)
                for j in range(d):
                    v = factor[c, (j * 256 + xb[:, j]).reshape(-1, 1) * K + np.arange(K)]
                    # v shape (m, K) - need to index properly
                # Better: vectorized indexing
                for j in range(d):
                    idx_j = j * 256 + xb[:, j]  # (m,)
                    v_j = factor[c, idx_j]       # (m, K)
                    sum_v += v_j
                    sum_v2 += v_j * v_j
                inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
                scores[:, c] += inter

            # Softmax loss gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            probs /= m  # dL/ds_c

            # Gradients
            g_bias = np.zeros_like(bias)
            g_linear = np.zeros_like(linear)
            g_factor = np.zeros_like(factor)

            for c in range(C):
                dc = probs[:, c]  # (m,)
                g_bias[c] = dc.sum()
                # Linear gradients
                for j in range(d):
                    idx_j = j * 256 + xb[:, j]
                    np.add.at(g_linear[c], idx_j, dc)
                # Factor gradients: dL/dv = dc * (sum_v - v)
                sum_v = np.zeros((m, K), np.float32)
                for j in range(d):
                    idx_j = j * 256 + xb[:, j]
                    sum_v += factor[c, idx_j]
                for j in range(d):
                    idx_j = j * 256 + xb[:, j]
                    v_j = factor[c, idx_j]  # (m, K)
                    grad_v = dc[:, None] * (sum_v - v_j)  # (m, K)
                    np.add.at(g_factor[c], idx_j[:, None] * K + np.arange(K), grad_v)

            # L2 regularization on linear and factor (not bias)
            g_linear += L2 * linear
            g_factor += L2 * factor

            grads = [g_bias, g_linear, g_factor]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += factor.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index (argmax). */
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
    if (d < 1 || d > 256 || K < 1 || K > 64 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (C + C * d * 256 + C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *factor = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int c = 0; c < C; c++) {
            const float *lin_c = linear + (long)c * d * 256;
            const float *fac_c = factor + (long)c * d * 256 * K;
            for (int j = 0; j < d; j++) scores[c] += lin_c[j * 256 + xi[j]];
            for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_v2[f] = 0.0f; }
            for (int j = 0; j < d; j++) {
                const float *v = fac_c + (long)(j * 256 + xi[j]) * K;
                for (int f = 0; f < K; f++) {
                    float vf = v[f];
                    sum_v[f] += vf;
                    sum_v2[f] += vf * vf;
                }
            }
            for (int f = 0; f < K; f++) scores[c] += 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```