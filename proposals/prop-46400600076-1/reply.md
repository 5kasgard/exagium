```hypothesis
Family: label-poly2 (linear on local degree-2 features). The 8x8 digit pixels have strong local correlations (strokes, loops); adding products of 4-connected neighbor pairs (210 features) to the 64 linear features captures this at ~4x linear inference cost. If dev accuracy ≤ 0.9613 (label-linear), the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100
D = 64
# 4-connected neighbor pairs on 8x8 grid (right, down, down-right, down-left)
PAIRS = []
for r in range(8):
    for c in range(8):
        i = r * 8 + c
        if c < 7: PAIRS.append((i, r * 8 + c + 1))
        if r < 7: PAIRS.append((i, (r + 1) * 8 + c))
        if r < 7 and c < 7: PAIRS.append((i, (r + 1) * 8 + c + 1))
        if r < 7 and c > 0: PAIRS.append((i, (r + 1) * 8 + c - 1))
N_PAIRS = len(PAIRS)  # 210
FEAT_DIM = D + N_PAIRS  # 274

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-pixel z-scoring (ordinal)
    mu = X_bytes.mean(axis=0).astype(np.float64)
    sd = X_bytes.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    X = (X_bytes - mu) / sd  # n x D

    # Quadratic features for neighbor pairs
    X_quad = np.empty((n, N_PAIRS), dtype=np.float64)
    for idx, (i, j) in enumerate(PAIRS):
        X_quad[:, idx] = X[:, i] * X[:, j]

    Z = np.concatenate([X, X_quad], axis=1).astype(np.float32)  # n x FEAT_DIM
    k = Z.shape[1]

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)

    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    beta1, beta2 = 0.9, 0.999

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)

            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)

            t += 1
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * (gW * gW)
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * (gb * gb)

            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)

            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)

    # Export: magic, d, n_pairs, C; mu[d], sd[d]; b[C]; W_linear[C][d]; W_quad[C][n_pairs]
    out = struct.pack("<4i", 0x504F4C32, D, N_PAIRS, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    for c in range(C):
        out += W[:D, c].astype("<f4").tobytes()
        out += W[D:, c].astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_pairs = hd[2], C = hd[3];
    if (d != 64 || n_pairs != 210 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 16 + 4L * (d + d + C + C * d + C * n_pairs);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *mu = p; p += d;
    const float *sd = p; p += d;
    const float *bias = p; p += C;
    const float *Wlin = p; p += (long)C * d;
    const float *Wquad = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64], scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sd[j];
        for (int c = 0; c < C; c++) {
            float s = bias[c];
            const float *wl = Wlin + (long)c * d;
            for (int j = 0; j < d; j++) s += z[j] * wl[j];
            const float *wq = Wquad + (long)c * n_pairs;
            int pair_idx = 0;
            for (int r = 0; r < 8; r++) {
                for (int c_ = 0; c_ < 8; c_++) {
                    int idx = r * 8 + c_;
                    if (c_ < 7) { int j = r * 8 + c_ + 1; s += z[idx] * z[j] * wq[pair_idx++]; }
                    if (r < 7) { int j = (r + 1) * 8 + c_; s += z[idx] * z[j] * wq[pair_idx++]; }
                    if (r < 7 && c_ < 7) { int j = (r + 1) * 8 + c_ + 1; s += z[idx] * z[j] * wq[pair_idx++]; }
                    if (r < 7 && c_ > 0) { int j = (r + 1) * 8 + c_ - 1; s += z[idx] * z[j] * wq[pair_idx++]; }
                }
            }
            scores[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```