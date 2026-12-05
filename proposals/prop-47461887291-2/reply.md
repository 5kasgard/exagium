```hypothesis
Family: label-fm (Factorization Machine with class-specific pairwise interactions).
Why: Adult has 14 mixed-type features where pairwise interactions (e.g., education × occupation, capital-gain × hours) are known to boost accuracy over linear models. A low-rank FM (k=4) adds only ~143KB weights and ~400 ops/item vs linear's 28 ops, capturing interactions without MLP's hidden layer. Beats linear (0.852) toward GBDT (0.866) at fraction of cost.
Failure signal: Dev accuracy ≤ 0.853 or Ir/item > 2000 (MLP16 territory).
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x464D3131 ("FM11"), d, k, C; float32 W_lin[d][256][C], V[d][256][k][C], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    types = card["input"]["types"]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    W_lin = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K, C)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    # Zero unseen categorical value (255)
    for j, t in enumerate(types):
        if t == "categorical":
            W_lin[j, 255, :] = 0
            V[j, 255, :, :] = 0

    params = [W_lin, V, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward pass
            scores = bias[None, :].repeat(B, axis=0)  # (B, C)
            for j in range(d):
                scores += W_lin[j, xb[:, j], :]       # (B, C)

            sum_v = np.zeros((B, K, C), np.float32)
            sum_v2 = np.zeros((B, K, C), np.float32)
            for j in range(d):
                v = V[j, xb[:, j], :, :]              # (B, K, C)
                sum_v += v
                sum_v2 += v * v

            interaction = 0.5 * (sum_v * sum_v - sum_v2)  # (B, K, C)
            scores += interaction.sum(axis=1)             # (B, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            grad_scores = probs
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B  # (B, C)

            # Backward pass
            grad_W_lin = np.zeros_like(W_lin)
            grad_V = np.zeros_like(V)
            grad_bias = grad_scores.sum(axis=0)

            for j in range(d):
                val = xb[:, j]  # (B,)

                # Linear gradient
                np.add.at(grad_W_lin[j], val, grad_scores)

                # FM gradient
                v_batch = V[j, val, :, :]                 # (B, K, C)
                factor = (sum_v - v_batch) * grad_scores[:, None, :]  # (B, K, C)
                for f in range(K):
                    for c in range(C):
                        np.add.at(grad_V[j, :, f, c], val, factor[:, f, c])

            # L2 regularization
            grad_W_lin += L2 * W_lin
            grad_V += L2 * V

            # Adam update
            grads = [grad_W_lin, grad_V, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            # Re-zero unseen categorical
            for j, typ in enumerate(types):
                if typ == "categorical":
                    W_lin[j, 255, :] = 0
                    V[j, 255, :, :] = 0

    # Export weights
    # Layout: magic, d, K, C; W_lin[d][256][C]; V[d][256][K][C]; bias[C]
    magic = 0x464D3131
    header = struct.pack("<4i", magic, d, K, C)
    w_lin_bytes = W_lin.astype("<f4").tobytes()
    v_bytes = V.astype("<f4").tobytes()
    bias_bytes = bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + w_lin_bytes + v_bytes + bias_bytes)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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
    if (nw < 16 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 256) {
        fprintf(stderr, "bad header dims\n"); return 3;
    }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *W_lin = (const float *)(hd + 4);
    const float *V = W_lin + (long)d * 256 * C;
    const float *bias = V + (long)d * 256 * K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float scores[2] = {bias[0], bias[1]};
        float sum_v[64][2] = {{0}};
        float sum_v2[64][2] = {{0}};

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            long base_lin = ((long)j * 256 + val) * C;
            scores[0] += W_lin[base_lin];
            scores[1] += W_lin[base_lin + 1];

            long base_v = ((long)j * 256 + val) * K * C;
            for (int f = 0; f < K; f++) {
                float v0 = V[base_v + f * C];
                float v1 = V[base_v + f * C + 1];
                sum_v[f][0] += v0; sum_v2[f][0] += v0 * v0;
                sum_v[f][1] += v1; sum_v2[f][1] += v1 * v1;
            }
        }

        for (int f = 0; f < K; f++) {
            scores[0] += 0.5f * (sum_v[f][0] * sum_v[f][0] - sum_v2[f][0]);
            scores[1] += 0.5f * (sum_v[f][1] * sum_v[f][1] - sum_v2[f][1]);
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```