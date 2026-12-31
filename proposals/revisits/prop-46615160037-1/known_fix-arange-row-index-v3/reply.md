```hypothesis
Family: label-blocklinear — 2×2 spatial pooling (16 block sums) followed by linear classification.
Why: Optdigits 8×8 digits have strong local correlation; 2×2 pooling captures stroke structure while suppressing pixel noise. With 16 features vs 64, inference is ~4× faster (precomputed lookup tables, 160 FMA vs 640). Same Adam/L2 recipe as label-linear ensures fair comparison.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear), meaning pooling discards discriminative per-pixel detail.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_BLOCKS, MAX_SUM = 16, 64  # 4×4 blocks of 2×2 pixels, each sum 0..64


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
    n, d = X.shape
    assert d == 64

    # 8×8 → 4×4 block sums (2×2 pooling)
    X_img = X.reshape(n, 8, 8)
    X_blocks = np.zeros((n, N_BLOCKS), dtype=np.uint16)
    for bi in range(4):
        for bj in range(4):
            idx = bi * 4 + bj
            X_blocks[:, idx] = X_img[:, 2*bi:2*bi+2, 2*bj:2*bj+2].sum(axis=(1, 2))

    # Per-block z-score statistics
    means = X_blocks.mean(axis=0).astype(np.float32)
    stds = X_blocks.std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0

    # Encoding tables: block × possible_sum → z-scored value
    enc = np.zeros((N_BLOCKS, MAX_SUM + 1), dtype=np.float32)
    for b in range(N_BLOCKS):
        for v in range(MAX_SUM + 1):
            enc[b, v] = (v - means[b]) / stds[b]

    # Design matrix
    Z = enc[np.arange(N_BLOCKS), X_blocks.T].T.astype(np.float32)  # (n, 16)

    # Logistic regression with Adam (same hyperparams as label-linear)
    rng = np.random.default_rng(SEED)
    W = np.zeros((N_BLOCKS, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def grad_softmax(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = grad_softmax(z @ W + b, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for p, gr, (m, v) in zip(params, [grad_W, grad_b], state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # Precompute T[block][sum][class] = enc[block][sum] * W[block, class]
    T = np.zeros((N_BLOCKS, MAX_SUM + 1, C), dtype=np.float32)
    for blk in range(N_BLOCKS):
        T[blk] = enc[blk, :, None] * W[blk, None, :]

    # Export: magic, n_blocks, max_sum, C, T, bias
    magic = 0x424C4F43  # "BLOC"
    out = struct.pack("<4i", magic, N_BLOCKS, MAX_SUM, C)
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    expected = 16 + 4 * (N_BLOCKS * (MAX_SUM + 1) * C + C)
    assert len(out) == expected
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
    if (nw < 16 || hd[0] != 0x424C4F43) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_blocks = hd[1], max_sum = hd[2], C = hd[3];
    if (n_blocks != 16 || max_sum != 64 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)n_blocks * (max_sum + 1) * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *bias = T + (long)n_blocks * (max_sum + 1) * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int c = 0; c < C; c++) acc[c] = bias[c];

        // 2×2 block sums on 8×8 row-major input
        for (int bi = 0; bi < 4; bi++) {
            for (int bj = 0; bj < 4; bj++) {
                int idx = bi * 4 + bj;
                int sum = xi[(2*bi)*8 + 2*bj] + xi[(2*bi)*8 + 2*bj+1]
                        + xi[(2*bi+1)*8 + 2*bj] + xi[(2*bi+1)*8 + 2*bj+1];
                const float *t = T + ((long)idx * (max_sum + 1) + sum) * C;
                for (int c = 0; c < C; c++) acc[c] += t[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```