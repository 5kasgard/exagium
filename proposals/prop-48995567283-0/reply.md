```hypothesis
Family: label-localquad (linear + local pairwise interactions on 8x8 grid).
Why: Digits have spatial stroke structure; linear model misses pixel interactions. Adding 112 adjacent-pair products (right/down neighbors) captures local curvature while staying fast (~2k FLOPs/item). Trained with same Adam recipe as label-linear for fair comparison.
Failure signal: Dev accuracy ≤ 0.965 (does not meaningfully beat label-linear's 0.9613).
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
    assert d == 64

    # Adjacent pairs in 8x8 grid: right and down neighbors
    pairs = []
    for r in range(8):
        for c in range(8):
            idx = r * 8 + c
            if c < 7:
                pairs.append((idx, idx + 1))
            if r < 7:
                pairs.append((idx, idx + 8))
    num_pairs = len(pairs)  # 112

    rng = np.random.default_rng(SEED)

    # Per-pixel normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    inv_std = 1.0 / std
    Z = ((X - mean) * inv_std).astype(np.float32)  # (n, 64)

    # Quadratic features: products of normalized adjacent pixels
    Z_quad = np.empty((X.shape[0], num_pairs), dtype=np.float32)
    for p, (j, k) in enumerate(pairs):
        Z_quad[:, p] = Z[:, j] * Z[:, k]

    Z_full = np.concatenate([Z, Z_quad], axis=1)  # (n, 176)
    k = Z_full.shape[1]

    # Initialize weights (Xavier for linear+quadratic combined)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_full[idx], y[idx]

            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)

            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    W_linear = W[:64]
    W_quad = W[64:]

    # Export: magic, d, num_pairs, C; mean[d], inv_std[d], W_linear[d][C], W_quad[num_pairs][C], bias[C]
    magic = 0x4C4F4351  # 'LOCQ'
    out = struct.pack("<4i", magic, d, num_pairs, C)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
    out += W_linear.astype("<f4").tobytes()
    out += W_quad.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x4C4F4351) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], num_pairs = hd[2], C = hd[3];
    if (d != 64 || num_pairs != 112 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 16L + (long)d * 4 * 2 + (long)d * C * 4 + (long)num_pairs * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *mean = (float *)(hd + 4);
    float *inv_std = mean + d;
    float *W_linear = inv_std + d;
    float *W_quad = W_linear + (long)d * C;
    float *bias = W_quad + (long)num_pairs * C;

    int pair_j[112], pair_k[112];
    int pidx = 0;
    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 8; c++) {
            int idx = r * 8 + c;
            if (c < 7) { pair_j[pidx] = idx; pair_k[pidx] = idx + 1; pidx++; }
            if (r < 7) { pair_j[pidx] = idx; pair_k[pidx] = idx + 8; pidx++; }
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) * inv_std[j];

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            float v = norm[j];
            const float *w = W_linear + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += v * w[c];
        }
        for (int p = 0; p < num_pairs; p++) {
            float v = norm[pair_j[p]] * norm[pair_k[p]];
            const float *w = W_quad + (long)p * C;
            for (int c = 0; c < C; c++) scores[c] += v * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```