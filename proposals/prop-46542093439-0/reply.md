```hypothesis
Factorization Machine (label-fm) with shared embeddings across classes.
Adult has strong pairwise interactions (education×occupation, marital-status×sex) that linear models miss.
FM captures all O(d²) interactions in O(d·k) parameters and compute. With k=8 it adds ~140 KB weights and ~2× linear latency.
Fails if dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 1500.
```
```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Learns per-byte linear weights + shared k-dim embeddings.
Score_c = bias_c + Σ_j linear_c[j][x_j] + 0.5*(||Σ_j embed[j][x_j]||² - Σ_j ||embed[j][x_j]||²)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # params: bias[C], linear[C, d, 256], embed[d, 256, K]
    bias = np.zeros(C, np.float32)
    linear = (rng.uniform(-0.01, 0.01, (C, d, 256)) * 0.01).astype(np.float32)
    embed = (rng.uniform(-0.01, 0.01, (d, 256, K)) * 0.01).astype(np.float32)

    # Adam state
    m_b, v_b = np.zeros_like(bias), np.zeros_like(bias)
    m_l, v_l = np.zeros_like(linear), np.zeros_like(linear)
    m_e, v_e = np.zeros_like(embed), np.zeros_like(embed)

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    t = 0

    for _ in range(max_steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward: compute scores for each sample and class
            # sum_v[bsz, K] = Σ_j embed[j, x_j]
            sum_v = np.zeros((bsz, K), np.float32)
            sum_v_sq = np.zeros((bsz, K), np.float32)
            lin_scores = np.zeros((bsz, C), np.float32)

            for j in range(d):
                xj = xb[:, j]
                sum_v += embed[j, xj]
                sum_v_sq += embed[j, xj] ** 2
                for c in range(C):
                    lin_scores[:, c] += linear[c, j, xj]

            inter = 0.5 * np.sum(sum_v ** 2 - sum_v_sq, axis=1)  # [bsz]
            scores = bias + lin_scores + inter[:, None]  # [bsz, C]

            # softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz  # dL/dscore [bsz, C]

            # gradients
            g_bias = probs.sum(axis=0)  # [C]
            g_linear = np.zeros_like(linear)
            g_embed = np.zeros_like(embed)

            for j in range(d):
                xj = xb[:, j]
                for c in range(C):
                    g_linear[c, j, xj] += probs[:, c]
                # d inter / d embed[j, xj] = (sum_v - embed[j, xj]) * dL/dscore_sum
                # dL/dscore_sum = Σ_c dL/dscore_c (since inter added to all classes equally)
                dl_dinter = probs.sum(axis=1)  # [bsz]
                for m in range(K):
                    g_embed[j, xj, m] += (sum_v[:, m] - embed[j, xj, m]) * dl_dinter

            # L2 regularization
            g_bias += L2 * bias
            g_linear += L2 * linear
            g_embed += L2 * embed

            # Adam update
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for param, grad, m, v in [
                (bias, g_bias, m_b, v_b),
                (linear, g_linear, m_l, v_l),
                (embed, g_embed, m_e, v_e),
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights: magic, d, K, C, bias[C], linear[C,d,256], embed[d,256,K]
    magic = 0x464D3130  # "FM10"
    header = struct.pack("<4i", magic, d, K, C)
    out = header + bias.astype("<f4").tobytes() + linear.astype("<f4").tobytes() + embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax).
 * Weights: magic 0x464D3130, d, K, C; float32 bias[C], linear[C][d][256], embed[d][256][K]. */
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
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v_sq = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int m = 0; m < K; m++) { sum_v[m] = 0.0f; sum_v_sq[m] = 0.0f; }
        for (int c = 0; c < C; c++) scores[c] = bias[c];

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_j = linear + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += lin_j[c];
            const float *emb_j = embed + ((long)j * 256 + v) * K;
            for (int m = 0; m < K; m++) {
                float e = emb_j[m];
                sum_v[m] += e;
                sum_v_sq[m] += e * e;
            }
        }

        float inter = 0.0f;
        for (int m = 0; m < K; m++) inter += sum_v[m] * sum_v[m] - sum_v_sq[m];
        inter *= 0.5f;
        for (int c = 0; c < C; c++) scores[c] += inter;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```