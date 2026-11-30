```hypothesis
Family: label-fm2 (factorization machine with adjacent pairwise interactions).
Why: Tinyshakespeare next-char prediction relies heavily on local bigram statistics (e.g., "th"→'e'). A linear model only sees per-position unigrams. This model adds explicit dot-products of learned embeddings for adjacent positions, capturing pairwise interactions with only O(d*K + C*d*K) extra parameters. With K=4 it adds ~5k multiply-adds per item (vs ~1k for linear) while remaining far cheaper than trees or MLPs.
Failure signal: If dev accuracy ≤ label-linear (0.3375) then adjacent pairwise interactions alone are insufficient or the embedding dimension is too small.
```

```python
"""label-fm2: Factorization machine with adjacent pairwise interactions for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic(0x464D3231), d, K, C (int32 each)
  embeddings[d][256][K] (float32)
  W[C][d][K]            (float32)
  U[C][d-1]             (float32)
  bias[C]               (float32)
"""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 64, 100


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

    # parameters
    E = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)      # embeddings
    W = (rng.normal(0, math.sqrt(2.0 / (d * K)), (C, d, K))).astype(np.float32)
    U = (rng.normal(0, math.sqrt(2.0 / (d - 1)), (C, d - 1))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [E, W, U, bias]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            # embeddings for each example and position: (B, d, K)
            emb = E[np.arange(d), xb.T].transpose(1, 0, 2)
            # linear part: (B, C)
            lin = np.einsum('bdk,cdk->bc', emb, W)
            # pairwise dots: (B, d-1)
            dots = np.sum(emb[:, :-1] * emb[:, 1:], axis=2)
            pair = dots @ U.T    # (B, C)
            scores = lin + pair + bias
            # softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B   # (B, C)

            # gradients
            # bias
            g_bias = grad_scores.sum(axis=0)
            # U
            g_U = grad_scores.T @ dots
            # W
            g_W = np.einsum('bc,bdk->cdk', grad_scores, emb)
            # emb gradient: (B, d, K)
            g_emb = np.einsum('bc,cdk->bdk', grad_scores, W)
            # add pairwise contributions
            # d/dots = grad_scores @ U  -> (B, d-1)
            g_dots = grad_scores @ U
            # d/dots_j = g_dots[:,j] * (emb_{j+1} for left, emb_{j-1} for right)
            g_emb[:, :-1] += g_dots[:, :, None] * emb[:, 1:]
            g_emb[:, 1:]  += g_dots[:, :, None] * emb[:, :-1]
            # accumulate into E
            g_E = np.zeros_like(E)
            np.add.at(g_E, (np.arange(d)[:, None], xb.T), g_emb.transpose(1, 0, 2))

            grads = [g_E, g_W, g_U, g_bias]

            # L2 regularization on all but bias
            grads[0] += L2 * E
            grads[1] += L2 * W
            grads[2] += L2 * U

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x464D3231  # "FM21"
    header = struct.pack("<4i", magic, d, K, C)
    body = (E.astype("<f4").tobytes() +
            W.astype("<f4").tobytes() +
            U.astype("<f4").tobytes() +
            bias.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-fm2 inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights layout (little-endian):
 *   magic(0x464D3231), d, K, C (int32)
 *   embeddings[d][256][K] (float32)
 *   W[C][d][K]            (float32)
 *   U[C][d-1]             (float32)
 *   bias[C]               (float32)
 */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 16 || C != 65 || K != 4) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 +
        4L * d * 256 * K +
        4L * C * d * K +
        4L * C * (d - 1) +
        4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W = E + d * 256 * K;
    const float *U = W + C * d * K;
    const float *bias = U + C * (d - 1);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float emb[16][4];
    float scores[65];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // load embeddings
        for (int j = 0; j < d; j++) {
            const float *src = E + (j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) emb[j][kk] = src[kk];
        }

        // initialize scores with bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];

        // linear part
        for (int j = 0; j < d; j++) {
            for (int c = 0; c < C; c++) {
                const float *w = W + (c * d + j) * K;
                float sum = 0.0f;
                for (int kk = 0; kk < K; kk++) sum += w[kk] * emb[j][kk];
                scores[c] += sum;
            }
        }

        // pairwise part
        for (int j = 0; j < d - 1; j++) {
            float dot = 0.0f;
            for (int kk = 0; kk < K; kk++) dot += emb[j][kk] * emb[j + 1][kk];
            for (int c = 0; c < C; c++) {
                scores[c] += U[c * (d - 1) + j] * dot;
            }
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```