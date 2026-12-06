```hypothesis
Family: label-fm (Factorization Machine). Optdigits pixels have strong pairwise spatial correlations (strokes, loops) that a linear model misses. FM adds factorized interactions at O(d·k·C) cost (d=64, k=4, C=10 → ~2.5K params), keeping inference fast. Training uses the same per-pixel z-scoring as label-linear plus Adam on W, V, b. Failure signal: dev accuracy ≤ 0.962 (no meaningful gain over linear's 0.9613) or inference cost > 2× label-linear.
```
```python
"""Factorization Machine for label tasks with fixed-size ordinal bytes.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic, d, k, C; float32 mu[d], sd[d], W[d][C], V[d][C][k], b[C]."""
import json, math, struct, sys

import numpy as np

K = 4                 # factorization rank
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
    C = card["classes"]
    d = X.shape[1]

    # per-feature z-scoring (ordinal 0..16, but bytes 0..255)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd)  # n x d

    rng = np.random.default_rng(SEED)
    # params
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    V = (rng.uniform(-1, 1, (d, C, K)) * math.sqrt(6.0 / (d * K))).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [W, V, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]                 # B x d
            yy = y[idx]                # B
            B = z.shape[0]

            # forward
            # linear: z @ W  -> B x C
            lin = z @ W + b            # B x C
            # interaction: for each class c, factor f
            # A = z @ V_c  -> B x K, B = sum(z^2 * V_c^2) -> B x K
            # inter_c = 0.5 * sum_f (A^2 - B)
            z2 = z * z                 # B x d
            inter = np.zeros((B, C), np.float32)
            A_cache = np.zeros((B, C, K), np.float32)
            for c in range(C):
                Vc = V[:, c, :]        # d x K
                A = z @ Vc             # B x K
                B_term = z2 @ (Vc * Vc)  # B x K
                A_cache[:, c, :] = A
                inter[:, c] = 0.5 * np.sum(A * A - B_term, axis=1)

            scores = lin + inter       # B x C

            # softmax + cross-entropy grad
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            g = (probs / B).astype(np.float32)  # B x C, dL/dscores

            # gradients
            # db = sum_b g
            g_b = g.sum(axis=0)
            # dW = z.T @ g  -> d x C
            g_W = z.T @ g
            # dV: for each c,f: sum_b g_{b,c} * (z_{b,i} * A_{b,c,f} - z_{b,i}^2 * V_{i,c,f})
            g_V = np.zeros_like(V)
            for c in range(C):
                gc = g[:, c]           # B
                Ac = A_cache[:, c, :]  # B x K
                # outer product: (gc * z).T @ Ac  -> d x K  for first term
                # (gc * z2).T @ (Vc * Vc)  -> d x K  for second term? Wait:
                # dL/dV_{i,c,f} = sum_b g_{b,c} * (z_{b,i} * A_{b,c,f} - z_{b,i}^2 * V_{i,c,f})
                # = sum_b (g_{b,c} * z_{b,i}) * A_{b,c,f} - sum_b (g_{b,c} * z_{b,i}^2) * V_{i,c,f}
                gz = gc[:, None] * z        # B x d
                gz2 = gc[:, None] * z2      # B x d
                term1 = gz.T @ Ac           # d x K
                term2 = (gz2.T @ (V[:, c, :] * V[:, c, :])) * V[:, c, :]  # d x K? No:
                # sum_b (gc_b * z2_{b,i}) * V_{i,c,f} = (gz2.T @ 1) * V_{i,c,f}? Wait.
                # V_{i,c,f} is constant wrt b. So sum_b (gc_b * z2_{b,i}) * V_{i,c,f} = (gz2.T @ 1_vec)_i * V_{i,c,f}
                # Actually: sum_b (gc_b * z2_{b,i}) is a vector of size d. Then multiply elementwise by V_{i,c,f} (for each f).
                sum_gz2 = gz2.sum(axis=0)   # d
                term2 = sum_gz2[:, None] * V[:, c, :]  # d x K
                g_V[:, c, :] = term1 - term2

            # L2 regularization
            g_W += L2 * W
            g_V += L2 * V

            grads = [g_W, g_V, g_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x464D3100  # "FM1\0"
    out = struct.pack("<4i", magic, d, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (ordinal 0..16). Output: 1 byte class index.
 * Weights format: magic(0x464D3100), d, k, C; float32 mu[d], sd[d], W[d][C], V[d][C][k], b[C] */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = (int)hd[1], K = (int)hd[2], C = (int)hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 16
        + (size_t)d * 4 * 2                     // mu, sd
        + (size_t)d * C * 4                     // W
        + (size_t)d * C * K * 4                 // V
        + (size_t)C * 4;                        // b
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *mu = p; p += d;
    const float *sd = p; p += d;
    const float *W = p; p += (size_t)d * C;
    const float *V = p; p += (size_t)d * C * K;
    const float *b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *scores = (float *)malloc(sizeof(float) * C);
    float *A = (float *)malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // linear term
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            float z = (xi[j] - mu[j]) / sd[j];
            for (int c = 0; c < C; c++) scores[c] += z * W[(size_t)j * C + c];
        }

        // interaction term
        memset(A, 0, sizeof(float) * C * K);
        for (int j = 0; j < d; j++) {
            float z = (xi[j] - mu[j]) / sd[j];
            float z2 = z * z;
            for (int c = 0; c < C; c++) {
                const float *Vjc = V + ((size_t)j * C + c) * K;
                float *Ac = A + (size_t)c * K;
                for (int f = 0; f < K; f++) {
                    Ac[f] += z * Vjc[f];
                }
            }
        }
        for (int c = 0; c < C; c++) {
            float *Ac = A + (size_t)c * K;
            float inter = 0.0f;
            for (int f = 0; f < K; f++) inter += Ac[f] * Ac[f];
            // subtract sum_j z_j^2 * V_{j,c,f}^2
            for (int j = 0; j < d; j++) {
                float z = (xi[j] - mu[j]) / sd[j];
                float z2 = z * z;
                const float *Vjc = V + ((size_t)j * C + c) * K;
                for (int f = 0; f < K; f++) inter -= z2 * Vjc[f] * Vjc[f];
            }
            scores[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```