```hypothesis
Family: label-fm (Factorization Machine with shared embeddings and linear output).
Why: Adult has 14 categorical features (255 bins each); pairwise interactions matter but full crosses are too large. A rank-8 FM adds only ~28k parameters, captures 2nd-order interactions, and inference stays O(d*k + k*C) ~ 140 FLOPs/item. It should beat label-linear (0.8524) by modeling feature interactions without the cost of GBDT/MLP.
Failure sign: dev accuracy ≤ label-linear (0.8524) or instructions/item > 2000 (label-linear is 719).
```

```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic 0x464D31, int32 d, k, C; float32 L[d][256][C], bias[C], V[d][256][k], U[k][C]."""
import json, math, struct, sys

import numpy as np

K = 8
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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Parameters
    L = np.zeros((d, 256, C), dtype=np.float32)          # linear weights
    V = (rng.uniform(-1, 1, (d, 256, K)) * math.sqrt(6.0 / (256 * d))).astype(np.float32)  # embeddings
    U = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)               # interaction -> class
    bias = np.zeros(C, dtype=np.float32)

    params = [L, V, U, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    n = X.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            # Forward
            lin = bias + np.sum(L[np.arange(d)[:, None], xb.T, :], axis=0)          # (B, C)
            s_vec = np.sum(V[np.arange(d)[:, None], xb.T, :], axis=0)               # (B, K)
            sq_vec = np.sum(V[np.arange(d)[:, None], xb.T, :] ** 2, axis=0)         # (B, K)
            I = 0.5 * (s_vec ** 2 - sq_vec)                                         # (B, K)
            inter = I @ U                                                           # (B, C)
            scores = lin + inter                                                    # (B, C)

            # Softmax gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = (probs / B).astype(np.float32)                            # (B, C)

            # Gradients
            grad_bias = grad_scores.sum(axis=0)                                     # (C,)

            grad_L = np.zeros_like(L)
            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if mask.any():
                        grad_L[j, v] += grad_scores[mask].sum(axis=0)

            grad_U = I.T @ grad_scores                                              # (K, C)
            grad_I = grad_scores @ U.T                                              # (B, K)

            grad_V = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                V_j = V[j, vals, :]                                                 # (B, K)
                diff = s_vec - V_j                                                  # (B, K)
                grad_V_j = grad_I * diff                                            # (B, K)
                for v in range(256):
                    mask = (vals == v)
                    if mask.any():
                        grad_V[j, v] += grad_V_j[mask].sum(axis=0)

            # L2 regularization
            grad_L += L2 * L
            grad_V += L2 * V
            grad_U += L2 * U

            grads = [grad_L, grad_V, grad_U, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x464D31
    out = struct.pack("<4i", magic, d, K, C)
    out += L.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += U.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: 1 byte class index. */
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
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }

    size_t expected = 16
        + (size_t)d * 256 * C * sizeof(float)   /* L */
        + (size_t)C * sizeof(float)             /* bias */
        + (size_t)d * 256 * K * sizeof(float)   /* V */
        + (size_t)K * C * sizeof(float);        /* U */
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *L = p; p += (size_t)d * 256 * C;
    const float *bias = p; p += C;
    const float *V = p; p += (size_t)d * 256 * K;
    const float *U = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s_vec = calloc(K, sizeof(float));
    float *sq_vec = calloc(K, sizeof(float));
    float *I = calloc(K, sizeof(float));
    float *scores = calloc(C, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* linear part */
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *L_jv = L + ((size_t)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += L_jv[c];
        }

        /* interaction part: s_vec = sum V, sq_vec = sum V^2 */
        memset(s_vec, 0, K * sizeof(float));
        memset(sq_vec, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *V_jv = V + ((size_t)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float v = V_jv[f];
                s_vec[f] += v;
                sq_vec[f] += v * v;
            }
        }
        for (int f = 0; f < K; f++) I[f] = 0.5f * (s_vec[f] * s_vec[f] - sq_vec[f]);

        for (int c = 0; c < C; c++) {
            float acc = 0.0f;
            for (int f = 0; f < K; f++) acc += I[f] * U[(size_t)f * C + c];
            scores[c] += acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(s_vec); free(sq_vec); free(I); free(scores);
    if (x) free(x);
    return 0;
}
```