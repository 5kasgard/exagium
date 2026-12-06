```hypothesis
Factorization Machine (FM) with class-specific latent vectors (rank 8). Adult income has strong pairwise feature interactions (e.g., education × occupation, marital-status × relationship) that linear models miss. FM captures these in O(d·K) time with shared low-rank embeddings, typically matching MLP accuracy on tabular data with less compute. If dev accuracy ≤ 0.855 (below label-mlp16's 0.859) or Ir/item > 1000, the model does not justify its complexity over label-linear.
```
```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 300000, 50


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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    W_lin = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    V = rng.normal(0, 0.01, (C, d, 256, K)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [W_lin, V, bias]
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

            lin_scores = np.zeros((B, C), np.float32)
            for j in range(d):
                lin_scores += W_lin[j, xb[:, j], :]

            inter_scores = np.zeros((B, C), np.float32)
            for c in range(C):
                sum_v = np.zeros((B, K), np.float32)
                sum_v_sq = np.zeros((B, K), np.float32)
                for j in range(d):
                    v = V[c, j, xb[:, j], :]
                    sum_v += v
                    sum_v_sq += v * v
                inter_scores[:, c] = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)

            scores = bias + lin_scores + inter_scores
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B

            grad_bias = grad_scores.sum(axis=0)

            grad_W_lin = np.zeros_like(W_lin)
            for j in range(d):
                np.add.at(grad_W_lin[j], xb[:, j], grad_scores)

            grad_V = np.zeros_like(V)
            for c in range(C):
                sum_v = np.zeros((B, K), np.float32)
                for j in range(d):
                    sum_v += V[c, j, xb[:, j], :]
                for j in range(d):
                    v = V[c, j, xb[:, j], :]
                    g = grad_scores[:, c, np.newaxis] * (sum_v - v)
                    np.add.at(grad_V[c, j], xb[:, j], g)

            grad_W_lin += L2 * W_lin
            grad_V += L2 * V
            grad_bias += L2 * bias

            grads = [grad_W_lin, grad_V, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<4i", 0x464D31, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16 + 4L * (C + (long)d * 256 * C + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W_lin = bias + C;
    const float *V = W_lin + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * C * K);
    float *sum_v_sq = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) {
                sum_v[c * K + kk] = 0.0f;
                sum_v_sq[c * K + kk] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            const float *w = W_lin + ((long)j * 256 + val) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];

            for (int c = 0; c < C; c++) {
                const float *v = V + ((long)c * d * 256 + (long)j * 256 + val) * K;
                for (int kk = 0; kk < K; kk++) {
                    float vv = v[kk];
                    sum_v[c * K + kk] += vv;
                    sum_v_sq[c * K + kk] += vv * vv;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float sv = sum_v[c * K + kk];
                inter += sv * sv - sum_v_sq[c * K + kk];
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