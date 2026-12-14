```hypothesis
Family: label-fm (Factorization Machine). The 8×8 optdigits pixels have strong local spatial correlations that a linear model misses. A rank-8 FM adds only ~5K parameters (vs 640 for linear) but captures all pairwise interactions via low-rank factorization, which is ideal for ordinal pixel data where nearby pixel products are informative. Inference is O(C·K·d) ≈ 5K ops, comparable to label-linear's cost but with far higher capacity. Failure signal: dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```
```python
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
    C = card["classes"]
    d = X.shape[1]

    mu = X.mean(axis=0).astype(np.float32)
    sigma = X.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    inv_sigma = 1.0 / sigma

    X_enc = (X.astype(np.float32) - mu) * inv_sigma
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    w = (rng.normal(0, 0.01, (C, d))).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, K, d))).astype(np.float32)

    params = [w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_enc[idx]
            yy = y[idx]
            b = x.shape[0]

            linear = x @ w.T
            V_flat = V.reshape(C * K, d)
            sum_f = x @ V_flat.T
            sum_sq_f = (x * x) @ (V_flat * V_flat).T
            sum_f = sum_f.reshape(b, C, K)
            sum_sq_f = sum_sq_f.reshape(b, C, K)
            interaction = 0.5 * np.sum(sum_f * sum_f - sum_sq_f, axis=2)
            scores = linear + interaction

            scores_max = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - scores_max)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            grad_scores = probs
            grad_scores[np.arange(b), yy] -= 1.0
            grad_scores /= b

            grad_w = (x.T @ grad_scores).T + L2 * w

            x2 = x * x
            grad_V = np.zeros_like(V)
            for c in range(C):
                g = grad_scores[:, c]
                g_x2 = g @ x2
                for f in range(K):
                    s = sum_f[:, c, f]
                    term1 = (g * s) @ x
                    grad_V[c, f] = term1 - g_x2 * V[c, f] + L2 * V[c, f]

            grads = [grad_w, grad_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<4i", 0x464D4C31, d, C, K)
    out += mu.astype("<f4").tobytes()
    out += inv_sigma.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16L + 4L * d * 2 + 4L * C * d + 4L * C * K * d;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float *mu = ptr; ptr += d;
    float *inv_sigma = ptr; ptr += d;
    float *w = ptr; ptr += C * d;
    float *V = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *encoded = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            encoded[j] = (xi[j] - mu[j]) * inv_sigma[j];
        }

        for (int c = 0; c < C; c++) {
            float linear = 0.0f;
            for (int j = 0; j < d; j++) {
                linear += w[c * d + j] * encoded[j];
            }

            float interaction = 0.0f;
            for (int f = 0; f < K; f++) {
                float s = 0.0f, sq = 0.0f;
                const float *Vcf = V + (c * K + f) * d;
                for (int j = 0; j < d; j++) {
                    float v = Vcf[j] * encoded[j];
                    s += v;
                    sq += v * v;
                }
                interaction += 0.5f * (s * s - sq);
            }
            scores[c] = linear + interaction;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```