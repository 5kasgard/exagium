```hypothesis
Factorization Machine (label-fm): learns per-value embeddings to capture pairwise feature interactions
efficiently. Adult has mixed categorical/ordinal features where interactions (e.g., education×occupation,
marital-status×sex) are known to be predictive. FM adds only O(d·K) params vs linear (K=8: ~32K total),
so inference stays fast. If dev accuracy ≤ label-linear (0.8524), pairwise interactions aren't the key
missing signal or K=8 is too small.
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

    W_lin = (rng.normal(0, 0.01, (C, d, 256))).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    params = [W_lin, b_lin, V]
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

            lin_scores = np.zeros((B, C), np.float32)
            for c in range(C):
                for j in range(d):
                    lin_scores[:, c] += W_lin[c, j, xb[:, j]]
                lin_scores[:, c] += b_lin[c]

            sum_f = np.zeros((B, K), np.float32)
            sum_sq_f = np.zeros((B, K), np.float32)
            for j in range(d):
                vj = V[j, xb[:, j], :]
                sum_f += vj
                sum_sq_f += vj * vj

            interaction = 0.5 * np.sum(sum_f * sum_f - sum_sq_f, axis=1, keepdims=True)
            scores = lin_scores + interaction

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grads_out = (probs / B).astype(np.float32)

            dW_lin = np.zeros_like(W_lin)
            db_lin = np.zeros_like(b_lin)
            dV = np.zeros_like(V)

            for c in range(C):
                db_lin[c] = grads_out[:, c].sum()
                for j in range(d):
                    dW_lin[c, j] = np.bincount(xb[:, j], weights=grads_out[:, c], minlength=256).astype(np.float32)

            grad_sum = grads_out.sum(axis=1)
            for j in range(d):
                vj = V[j, xb[:, j], :]
                diff = (sum_f - vj) * grad_sum[:, np.newaxis]
                for f in range(K):
                    dV[j, :, f] += np.bincount(xb[:, j], weights=diff[:, f], minlength=256).astype(np.float32)

            dW_lin += L2 * W_lin
            dV += L2 * V

            grads = [dW_lin, db_lin, dV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x464D5F31
    out = struct.pack("<4i", magic, d, K, C)
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long expected = 16L + 4L * ((long)C * d * 256 + C + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *W_lin = p; p += (long)C * d * 256;
    const float *b_lin = p; p += C;
    const float *V = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_f = malloc(sizeof(float) * K);
    float *sum_sq_f = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b_lin[c];
        for (int f = 0; f < K; f++) { sum_f[f] = 0.0f; sum_sq_f[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++)
                scores[c] += W_lin[((long)c * d + j) * 256 + v];
            const float *ve = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = ve[f];
                sum_f[f] += val;
                sum_sq_f[f] += val * val;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += 0.5f * (sum_f[f] * sum_f[f] - sum_sq_f[f]);
        for (int c = 0; c < C; c++) scores[c] += inter;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```