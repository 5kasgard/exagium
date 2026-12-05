```hypothesis
Family: label-fm (Factorization Machine). Adult income has strong pairwise interactions
(education×occupation, age×hours/week). FM models all pairs in O(d·K) inference
(d=14, K=4) with ~90 KB weights. Expects to beat label-linear (0.8524) by capturing
interactions while staying near its speed (719 Ir/item). Failure: dev acc ≤0.853 or
Ir/item >1500.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via
latent vectors. python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Exports per-byte lookup tables:
magic 0x464D4C31, d, K, C; float32 T[d][256][C], V[d][256][K], W2[K][C], b[C]."""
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
    rng = np.random.default_rng(SEED)

    # Parameters: T[d,256,C], V[d,256,K], W2[K,C], b[C]
    scale = 0.01
    T = (rng.normal(0, scale, (d, 256, C))).astype(np.float32)
    V = (rng.normal(0, scale, (d, 256, K))).astype(np.float32)
    W2 = (rng.normal(0, scale, (K, C))).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [T, V, W2, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            bs = xb.shape[0]

            # Forward
            # Linear part: sum_j T[j, xb[:,j], :] -> (b, C)
            lin = b + np.sum(T[np.arange(d), xb.T, :], axis=0)  # (b, C)

            # FM part: 0.5 * sum_k ( (sum_j V[j,x_j,k])^2 - sum_j V[j,x_j,k]^2 ) * W2[k,:]
            sum_v = np.sum(V[np.arange(d), xb.T, :], axis=0)       # (b, K)
            sum_sq_v = np.sum(V[np.arange(d), xb.T, :]**2, axis=0) # (b, K)
            inter = 0.5 * (sum_v**2 - sum_sq_v)                    # (b, K)
            fm = inter @ W2                                        # (b, C)

            scores = lin + fm                                      # (b, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)  # (b, C)
            probs[np.arange(bs), yb] -= 1.0
            grad_scores = (probs / bs).astype(np.float32)              # (b, C)

            # Gradients
            # db = sum_c grad_scores
            g_b = grad_scores.sum(axis=0)

            # dT[j, v, c] = sum_{i: xb[i,j]=v} grad_scores[i, c]
            g_T = np.zeros_like(T)
            for j in range(d):
                np.add.at(g_T[j], xb[:, j], grad_scores)

            # dW2[k, c] = sum_i inter[i, k] * grad_scores[i, c]
            g_W2 = inter.T @ grad_scores

            # dV[j, v, k] = sum_{i: xb[i,j]=v} grad_scores[i, :] @ W2[k, :] * (sum_v[i,k] - V[j,v,k])
            # Vectorized per feature
            g_V = np.zeros_like(V)
            # For each sample i, feature j: coeff = (grad_scores[i] @ W2[k]) * (sum_v[i,k] - V[j, xb[i,j], k])
            # grad_scores[i] @ W2 -> (b, K)
            grad_inter = grad_scores @ W2.T  # (b, K)
            for j in range(d):
                v_idx = xb[:, j]  # (b,)
                # For each k: (sum_v[:,k] - V[j, v_idx, k]) * grad_inter[:,k]
                diff = sum_v - V[j, v_idx, :]  # (b, K)
                g_v_j = diff * grad_inter       # (b, K)
                np.add.at(g_V[j], v_idx, g_v_j)

            # L2 regularization
            g_T += L2 * T
            g_V += L2 * V
            g_W2 += L2 * W2
            # no L2 on bias

            grads = [g_T, g_V, g_W2, g_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    MAGIC = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += T.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax).
 * Weights: magic 0x464D4C31, d, K, C; float32 T[d][256][C], V[d][256][K], W2[K][C], b[C]. */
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
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L
        + 4L * d * 256 * C
        + 4L * d * 256 * K
        + 4L * K * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *V = T + (long)d * 256 * C;
    const float *W2 = V + (long)d * 256 * K;
    const float *b = W2 + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_sq_v = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int kk = 0; kk < K; kk++) { sum_v[kk] = 0.0f; sum_sq_v[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *Tj = T + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += Tj[c];
            const float *Vj = V + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float vv = Vj[kk];
                sum_v[kk] += vv;
                sum_sq_v[kk] += vv * vv;
            }
        }

        for (int kk = 0; kk < K; kk++) {
            float inter = 0.5f * (sum_v[kk] * sum_v[kk] - sum_sq_v[kk]);
            const float *W2k = W2 + (long)kk * C;
            for (int c = 0; c < C; c++) scores[c] += inter * W2k[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```