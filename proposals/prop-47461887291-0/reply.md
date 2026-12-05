```hypothesis
Family: label-fm (Factorization Machine). 
Why: Optdigits pixels have strong local pairwise interactions (strokes, curves) that a linear model misses. A factorization machine with K=4 latent factors captures all pairwise interactions in O(K·d) time and ~13 KB weights, adding minimal inference cost over label-linear. 
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or instructions/item > 2× label-linear.
```
```python
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_bytes.shape[0]

    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std

    rng = np.random.default_rng(SEED)
    W = (rng.normal(0, 0.01, (C, d))).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, d, K))).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    params = [W, V, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]
            yy = y[idx]
            B = x.shape[0]

            scores = x @ W.T + b
            for f in range(K):
                Vf = V[:, :, f]
                sum_vx = x @ Vf.T
                sum_vx2 = (x * x) @ (Vf * Vf).T
                scores += 0.5 * (sum_vx * sum_vx - sum_vx2)

            scores_max = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - scores_max)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = probs / B

            grad_W = x.T @ grad_scores + L2 * W
            grad_W = grad_W.T
            grad_b = grad_scores.sum(axis=0)

            grad_V = np.zeros_like(V)
            for f in range(K):
                Vf = V[:, :, f]
                A = x @ Vf.T
                term1 = (grad_scores * A).T @ x
                term2 = Vf * (grad_scores.T @ (x * x))
                grad_V[:, :, f] = term1 - term2 + L2 * Vf

            grads = [grad_W, grad_V, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x464D4C31
    out = struct.pack("<4i", magic, d, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    long expected = 16 + 4L * (d * 2 + (long)C * d + (long)C * d * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W = std + d;
    const float *V = W + (long)C * d;
    const float *b = V + (long)C * d * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);
    float *sum_vx = malloc(sizeof(float) * C);
    float *sum_vx2 = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int c = 0; c < C; c++) {
            float score = b[c];
            for (int j = 0; j < d; j++) {
                score += x_norm[j] * W[(long)c * d + j];
            }
            scores[c] = score;
        }

        for (int f = 0; f < K; f++) {
            for (int c = 0; c < C; c++) {
                sum_vx[c] = 0.0f;
                sum_vx2[c] = 0.0f;
            }
            for (int j = 0; j < d; j++) {
                float xj = x_norm[j];
                float xj2 = xj * xj;
                for (int c = 0; c < C; c++) {
                    float v = V[((long)c * d + j) * K + f];
                    sum_vx[c] += v * xj;
                    sum_vx2[c] += v * v * xj2;
                }
            }
            for (int c = 0; c < C; c++) {
                scores[c] += 0.5f * (sum_vx[c] * sum_vx[c] - sum_vx2[c]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(x_norm);
    free(scores);
    free(sum_vx);
    free(sum_vx2);
    return 0;
}
```