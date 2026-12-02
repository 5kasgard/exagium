```hypothesis
Family: label-poly2 (degree-2 polynomial logistic regression). All 64 pixels are ordinal 0..16; a linear model misses pixel interactions (strokes, corners, loops). Adding all 2016 pairwise products z_i*z_j lets a linear classifier capture 2nd-order shape structure. Train: same Adam recipe as label-linear on 2080 features (64 linear + 2016 quadratic). Infer: compute z-scored pixels via lookup, then linear + quadratic dot products. Expected: ~0.970 dev accuracy at ~15k Ir/item (3× label-linear cost, 2× faster than label-mlp16). Failure signal: dev accuracy ≤ 0.962 (interactions don't help enough to justify cost).
```
```python
import json, math, struct, sys

import numpy as np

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

    # z-score parameters for ordinal features (all 64 are ordinal per card)
    mu = np.zeros(d, np.float64)
    sd = np.zeros(d, np.float64)
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu[j] = v.mean()
        sd[j] = v.std() or 1.0

    n = X.shape[0]
    n_quad = d * (d - 1) // 2
    n_feat = d + n_quad

    # Build feature matrix: linear z_j, then quadratic z_j*z_k (j<k)
    Z = np.zeros((n, n_feat), dtype=np.float32)
    for j in range(d):
        Z[:, j] = (X[:, j].astype(np.float32) - mu[j]) / sd[j]
    idx = d
    for j in range(d):
        zj = Z[:, j]
        for k in range(j + 1, d):
            Z[:, idx] = zj * Z[:, k]
            idx += 1

    # Logistic regression with Adam
    W = (rng.uniform(-1, 1, (n_feat, C)) * math.sqrt(6.0 / n_feat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            g = softmax_grad(scores, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export: magic, d, C, n_quad, mu[d], sd[d], W_lin[d*C], W_quad[n_quad*C], b[C] (all float32 LE)
    magic = 0x504F4C32  # "2LOP" little-endian
    out = struct.pack("<4i", magic, d, C, n_quad)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W[:d].astype("<f4").tobytes()
    out += W[d:].astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], n_quad = hd[3];
    int n_feat = d + n_quad;
    long expected = 16L + 4L * (2L * d + (long)n_feat * C + C);
    if (C < 1 || C > 256 || nw != expected) {
        fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected);
        return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *W_lin = sd + d;
    const float *W_quad = W_lin + (long)d * C;
    const float *b = W_quad + (long)n_quad * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) / sd[j];
        }

        for (int c = 0; c < C; c++) {
            scores[c] = b[c];
            for (int j = 0; j < d; j++) {
                scores[c] += z[j] * W_lin[(long)j * C + c];
            }
        }

        int idx = 0;
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            for (int k = j + 1; k < d; k++) {
                float prod = zj * z[k];
                const float *w = W_quad + (long)idx * C;
                for (int c = 0; c < C; c++) {
                    scores[c] += prod * w[c];
                }
                idx++;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```