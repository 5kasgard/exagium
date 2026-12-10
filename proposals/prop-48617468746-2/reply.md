```hypothesis
Family: label-fm (Factorization Machine). The Adult dataset has strong pairwise interactions (e.g., education×occupation, marital-status×relationship) that linear models miss. An FM learns a latent vector per (feature, value) pair, capturing all pairwise interactions in O(d·K) params and inference time (d=14 features, K=8 latent dim). This is far more parameter-efficient than an MLP and faster than GBDT, while modeling non-linearities the linear baseline cannot.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or inference instructions/item > 2× label-linear (~1500 Ir/item).
```
```python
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
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Parameters per class: linear weights (d, 256), latent vectors (d, 256, K), bias (C,)
    W_lin = rng.normal(0, 0.01, (C, d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (C, d, 256, K)).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [W_lin, V, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            # Forward: scores[c, i] = b[c] + sum_j W_lin[c,j,xb[i,j]] + 0.5*(||sum_j V[c,j,xb[i,j]]||^2 - sum_j ||V[c,j,xb[i,j]]||^2)
            scores = np.zeros((C, B), np.float32)
            sum_v_cache = np.zeros((C, B, K), np.float32)
            for c in range(C):
                lin = b[c]
                for j in range(d):
                    lin += W_lin[c, j, xb[:, j]]
                sum_v = np.zeros((B, K), np.float32)
                sum_sq = np.zeros(B, np.float32)
                for j in range(d):
                    vj = V[c, j, xb[:, j]]
                    sum_v += vj
                    sum_sq += np.sum(vj * vj, axis=1)
                sq_sum_v = np.sum(sum_v * sum_v, axis=1)
                inter = 0.5 * (sq_sum_v - sum_sq)
                scores[c] = lin + inter
                sum_v_cache[c] = sum_v

            # Softmax loss gradient
            scores = scores.T
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grads_out = probs / B  # (B, C)

            # Backward
            grad_b = grads_out.sum(axis=0)
            grad_W_lin = np.zeros_like(W_lin)
            grad_V = np.zeros_like(V)

            for c in range(C):
                g = grads_out[:, c]
                # Linear gradients
                for j in range(d):
                    np.add.at(grad_W_lin[c, j], xb[:, j], g)
                # Interaction gradients
                sum_v = sum_v_cache[c]
                for j in range(d):
                    vj = V[c, j, xb[:, j]]
                    diff = g[:, None] * (sum_v - vj)
                    for kk in range(K):
                        np.add.at(grad_V[c, j, :, kk], xb[:, j], diff[:, kk])

            # Adam with L2 added to gradient
            grads = [grad_W_lin, grad_V, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr += L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: magic, d, K, C; then W_lin (C*d*256), V (C*d*256*K), b (C) as float32 LE
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, K, C)
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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
    if (C < 1 || C > 256 || d < 1 || d > 256 || K < 1 || K > 256) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 16 + 4L * ((long)C * d * 256 + (long)C * d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *W_lin = p; p += (long)C * d * 256;
    const float *V = p; p += (long)C * d * 256 * K;
    const float *b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            float acc = b[c];
            for (int j = 0; j < d; j++)
                acc += W_lin[((long)c * d + j) * 256 + xi[j]];

            for (int kk = 0; kk < K; kk++) sum_v[kk] = 0.0f;
            float sum_sq = 0.0f;
            for (int j = 0; j < d; j++) {
                const float *v_ptr = V + ((long)c * d + j) * 256 * K + (long)xi[j] * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = v_ptr[kk];
                    sum_v[kk] += val;
                    sum_sq += val * val;
                }
            }
            float sq_sum_v = 0.0f;
            for (int kk = 0; kk < K; kk++) sq_sum_v += sum_v[kk] * sum_v[kk];
            scores[c] = acc + 0.5f * (sq_sum_v - sum_sq);
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(sum_v);
    free(scores);
    return 0;
}
```