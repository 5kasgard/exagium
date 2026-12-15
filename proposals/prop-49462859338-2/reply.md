```hypothesis
Factorization Machine (FM) with 8-dim shared embeddings captures pairwise interactions (e.g., education×occupation) critical for Adult, while factorized structure keeps inference at ~300 FLOPs/item (linear is ~100). The 36K parameters vs linear's 7K add interaction modeling without MLP depth. If dev accuracy ≤ 0.8524 (label-linear) or instr/item ≥ 2× linear (~1400), the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy. Exports per-feature-value linear weights and shared embeddings.
Format: magic 0x464D3130, d, k, C; float32 bias[C], linear[d][256][C], embed[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 600000, 100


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
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    bias = np.zeros(C, np.float32)
    linear = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    params = [bias, linear, embed]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            v = embed[np.arange(d)[None, :], xb[:, :, None], :]
            sum_v = np.sum(v, axis=1)
            sum_v2 = np.sum(v * v, axis=1)
            inter = 0.5 * (sum_v * sum_v - sum_v2)
            inter_scalar = np.sum(inter, axis=1)

            scores = bias[None, :] + np.sum(linear[np.arange(d)[None, :], xb[:, :, None], :], axis=1)
            scores += inter_scalar[:, None]

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B

            grad_bias = grad_scores.sum(axis=0)

            grad_linear = np.zeros_like(linear)
            for j in range(d):
                xj = xb[:, j]
                for c in range(C):
                    np.add.at(grad_linear[j, :, c], xj, grad_scores[:, c])

            grad_embed = np.zeros_like(embed)
            grad_inter = grad_scores.sum(axis=1)
            for j in range(d):
                xj = xb[:, j]
                v_j = v[:, j, :]
                term = grad_inter[:, None] * (sum_v - v_j)
                for f in range(K):
                    np.add.at(grad_embed[j, :, f], xj, term[:, f])

            grad_linear += L2 * linear
            grad_embed += L2 * embed

            grads = [grad_bias, grad_linear, grad_embed]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v_ = state[i]
                m *= 0.9; m += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index.
 * Weights: magic 0x464D3130, d, k, C; float32 bias[C], linear[d][256][C], embed[d][256][k]. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || K < 1 || K > 256) {
        fprintf(stderr, "bad dims\n"); return 3;
    }
    long expected = 16 + 4L * (C + (long)d * 256 * C + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed = linear + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    float *sum_v = malloc(K * sizeof(float));
    float *sum_v2 = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *lin_jv = linear + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += lin_jv[c];
        }

        for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_v2[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *emb_jv = embed + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = emb_jv[f];
                sum_v[f] += val;
                sum_v2[f] += val * val;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);
        for (int c = 0; c < C; c++) scores[c] += inter;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```