```hypothesis
Family: label-fm (Factorization Machine with shared factors across classes).
Why: FMs capture pairwise feature interactions via low-rank factorization, crucial for tabular data with mixed categorical/numerical features like Adult. They often outperform linear models (label-linear: 0.8524) and approach GBDT accuracy with fewer parameters than MLPs. Shared factors across classes keep inference fast (O(d*K + C) per item).
Failure condition: If dev accuracy ≤ 0.8524 (no improvement over label-linear) or Ir/item ≥ 2000 (not cost-effective vs label-mlp16's 2325 at 0.8591).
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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    linear = (rng.uniform(-1, 1, (d, 256, C)) * math.sqrt(6.0 / 256)).astype(np.float32)
    factor = (rng.uniform(-1, 1, (d, 256, K)) * math.sqrt(6.0 / 256)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [linear, factor, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            linear_part = np.zeros((B, C), np.float32)
            factor_sum = np.zeros((B, K), np.float32)
            factor_sq_sum = np.zeros((B, K), np.float32)

            for j in range(d):
                v = xb[:, j]
                linear_part += linear[j, v, :]
                factor_sum += factor[j, v, :]
                factor_sq_sum += factor[j, v, :] ** 2

            interaction = 0.5 * np.sum(factor_sum ** 2 - factor_sq_sum, axis=1, keepdims=True)
            scores = bias + linear_part + interaction

            scores_max = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - scores_max)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B

            dbias = grad_scores.sum(axis=0)
            dlinear = np.zeros_like(linear)
            dfactor = np.zeros_like(factor)

            for j in range(d):
                v = xb[:, j]
                np.add.at(dlinear[j], v, grad_scores)
                grad_sum_c = grad_scores.sum(axis=1)
                diff = factor_sum - factor[j, v, :]
                weighted_diff = diff * grad_sum_c[:, None]
                np.add.at(dfactor[j], v, weighted_diff)

            dlinear += L2 * linear
            dfactor += L2 * factor

            grads = [dlinear, dfactor, dbias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += factor.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (C < 1 || C > 256 || K < 1 || K > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * d * 256 * (C + K) + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *factor = linear + (long)d * 256 * C;
    const float *bias = factor + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *factor_sum = malloc(sizeof(float) * K);
    float *factor_sq_sum = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(scores, bias, sizeof(float) * C);
        for (int f = 0; f < K; f++) {
            factor_sum[f] = 0.0f;
            factor_sq_sum[f] = 0.0f;
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin = linear + ((long)j * 256 + v) * C;
            const float *fac = factor + ((long)j * 256 + v) * K;
            for (int c = 0; c < C; c++) scores[c] += lin[c];
            for (int f = 0; f < K; f++) {
                float fv = fac[f];
                factor_sum[f] += fv;
                factor_sq_sum[f] += fv * fv;
            }
        }

        for (int f = 0; f < K; f++) {
            float inter = 0.5f * (factor_sum[f] * factor_sum[f] - factor_sq_sum[f]);
            for (int c = 0; c < C; c++) scores[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```