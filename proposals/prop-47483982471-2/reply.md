```hypothesis
We propose a Factorization Machine family ("label-fm") that models pairwise feature interactions via low-rank latent vectors (k=8). On tabular data like Adult, interactions between categorical and ordinal features are known to boost accuracy over linear models, while the small latent dimension keeps inference fast. The FM adds only ~32k parameters and computes interactions in O(d*k) time. If dev accuracy does not exceed label-linear (0.8524) or per-item cost is significantly higher, the family does not justify its complexity.
```
```python
"""Factorization Machine for tabular label tasks: FM with linear + pairwise interactions (low-rank).
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x464D31, d, k, C; float32 linear[d][256][C], latent[d][256][k], bias[C]."""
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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Parameters: linear (d,256,C), latent (d,256,K), bias (C,)
    linear = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    latent = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [linear, latent, bias]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward
            # Linear part: bias + sum_j linear[j, xb[:,j], :]
            scores = bias.copy()  # (C,)
            for j in range(d):
                scores += linear[j, xb[:, j], :].sum(axis=0)
            scores = np.broadcast_to(scores, (B, C)).copy()  # (B, C)

            # Interaction part: 0.5 * sum_u ( (sum_j latent[j,xb_j,u])^2 - sum_j latent[j,xb_j,u]^2 )
            sum_vec = np.zeros((B, K), np.float32)
            sum_sq = np.zeros((B, K), np.float32)
            for j in range(d):
                lv = latent[j, xb[:, j], :]  # (B, K)
                sum_vec += lv
                sum_sq += lv * lv
            interaction = 0.5 * ((sum_vec * sum_vec - sum_sq).sum(axis=1))  # (B,)
            # Add to class 1 only (class 0 logit stays as linear+bias)
            scores[:, 1] += interaction

            # Softmax + cross-entropy gradient
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            grad_scores = probs
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B  # (B, C)

            # Gradients
            grad_linear = np.zeros_like(linear)
            grad_latent = np.zeros_like(latent)
            grad_bias = grad_scores.sum(axis=0)

            # Linear gradients
            for j in range(d):
                np.add.at(grad_linear[j], xb[:, j], grad_scores)

            # Interaction gradients
            d_interaction = grad_scores[:, 1]  # (B,)
            d_sum_vec = d_interaction[:, None] * sum_vec          # (B, K)
            d_sum_sq = -d_interaction[:, None]                   # (B, K)
            for j in range(d):
                lv = latent[j, xb[:, j], :]  # (B, K)
                # d_latent = d_sum_vec + 2 * lv * d_sum_sq
                g_lv = d_sum_vec + 2.0 * lv * d_sum_sq
                np.add.at(grad_latent[j], xb[:, j], g_lv)

            # L2 regularization
            grad_linear += L2 * linear
            grad_latent += L2 * latent
            grad_bias += L2 * bias

            grads = [grad_linear, grad_latent, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x464D31  # 'FM1'
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += linear.astype("<f4").tobytes()
    out += latent.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index (argmax over 2 classes). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d * 256 * (C + K) + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *latent = linear + (long)d * 256 * C;
    const float *bias = latent + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_vec = calloc(K, sizeof(float));
    float *sum_sq = calloc(K, sizeof(float));
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        scores[0] = bias[0];
        scores[1] = bias[1];
        memset(sum_vec, 0, K * sizeof(float));
        memset(sum_sq, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *lin = linear + ((long)j * 256 + v) * C;
            scores[0] += lin[0];
            scores[1] += lin[1];
            const float *lv = latent + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float val = lv[u];
                sum_vec[u] += val;
                sum_sq[u] += val * val;
            }
        }
        float interaction = 0.0f;
        for (int u = 0; u < K; u++) {
            float sv = sum_vec[u];
            interaction += sv * sv - sum_sq[u];
        }
        scores[1] += 0.5f * interaction;

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    free(sum_vec); free(sum_sq);
    return 0;
}
```