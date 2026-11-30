```hypothesis
Family: label-fm (Factorization Machine). Captures pairwise feature interactions via low-rank embeddings, which are crucial for tabular data with mixed categorical/numeric features. Should outperform label-linear by modeling interactions while keeping inference fast (O(d*k)). If it fails to beat label-linear, the embedding dimension may be too small or the optimization may not converge well on this dataset.
```
```python
"""Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. FM with embedding dimension K.
Adam lr=1e-2, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x464D4C31, d, K, C; float32 bias[C], linear[d][256][C], embed[d][256][K][C]."""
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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters: bias[C], linear[d,256,C], embed[d,256,K,C]
    bias = np.zeros(C, np.float32)
    linear = (rng.normal(0, 0.01, (d, 256, C)) * 0.01).astype(np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, K, C)) * 0.01).astype(np.float32)

    params = [bias, linear, embed]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward
            # bias term
            scores = bias[None, :]  # (1, C) -> (B, C) via broadcasting later
            # linear term: sum_j linear[j, xb[:,j], :]
            lin = np.zeros((B, C), np.float32)
            for j in range(d):
                lin += linear[j, xb[:, j], :]
            # interaction term: 0.5 * sum_k ( (sum_j v_jk)^2 - sum_j v_jk^2 )
            inter = np.zeros((B, C), np.float32)
            for c in range(C):
                sum_v = np.zeros((B, K), np.float32)
                sum_v2 = np.zeros((B, K), np.float32)
                for j in range(d):
                    v = embed[j, xb[:, j], :, c]  # (B, K)
                    sum_v += v
                    sum_v2 += v * v
                inter[:, c] = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)

            scores = scores + lin + inter  # (B, C)

            # Softmax cross-entropy gradient
            max_s = np.max(scores, axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B  # (B, C)

            # Gradients
            grad_bias = np.sum(grad_scores, axis=0).astype(np.float32)
            grad_linear = np.zeros_like(linear)
            grad_embed = np.zeros_like(embed)

            for j in range(d):
                idx_j = xb[:, j]
                # linear gradient
                np.add.at(grad_linear[j], idx_j, grad_scores)
                # embed gradient
                for c in range(C):
                    g = grad_scores[:, c]  # (B,)
                    v = embed[j, idx_j, :, c]  # (B, K)
                    sum_v = np.zeros((B, K), np.float32)
                    for jj in range(d):
                        sum_v += embed[jj, xb[:, jj], :, c]
                    # d(inter)/dv = g * (sum_v - v)
                    grad_v = g[:, None] * (sum_v - v)
                    np.add.at(grad_embed[j, :, :, c], idx_j, grad_v)

            # L2 regularization
            grad_linear += L2 * linear
            grad_embed += L2 * embed

            grads = [grad_bias, grad_linear, grad_embed]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, K, C
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (feature indices 0-255). Output: one byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L
        + 4L * C
        + 4L * d * 256 * C
        + 4L * d * 256 * K * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed = linear + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        // linear term
        for (int j = 0; j < d; j++) {
            int idx = xi[j];
            const float *lin = linear + ((long)j * 256 + idx) * C;
            for (int c = 0; c < C; c++) scores[c] += lin[c];
        }

        // interaction term
        for (int c = 0; c < C; c++) {
            memset(sum_v, 0, K * sizeof(float));
            memset(sum_v2, 0, K * sizeof(float));
            for (int j = 0; j < d; j++) {
                int idx = xi[j];
                const float *v = embed + (((long)j * 256 + idx) * K + (long)0) * C + c;
                // v is strided by C in the last dimension? Actually embed layout: [d][256][K][C]
                // So for fixed j, idx, c, the K floats are contiguous? No, we have embed[j][idx][k][c].
                // In memory: embed + (j*256 + idx)*K*C + k*C + c.
                // We need to sum over k. Let's loop over k.
                for (int kk = 0; kk < K; kk++) {
                    float val = v[kk * C];
                    sum_v[kk] += val;
                    sum_v2[kk] += val * val;
                }
            }
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) inter += sum_v[kk] * sum_v[kk] - sum_v2[kk];
            scores[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```