```hypothesis
Family: label-spatial-linear (linear model on spatially expanded features).
Why: 8x8 digit pixels have local structure (strokes, curves) that a plain linear model misses.
Adding 2x2 block sums (16), horizontal/vertical adjacent products (56+56) to raw pixels (64)
gives 192 features capturing local density and edge information. Logistic regression on these
should reach ~97% accuracy (between linear 96.1% and MLP 97.7%) at ~2k FMAs/item,
comparable to label-linear's 5k Ir/item. Failure: if dev accuracy ≤ 96.2% or Ir/item > 15k.
```
```python
"""label-spatial-linear: Linear model on spatially expanded features for 8x8 digit images.
Features: 64 raw pixels + 16 2x2 block sums + 56 horizontal adjacent products + 56 vertical adjacent products = 192.
Train: python3 -s -P train.py card.json train.in train.key weights.bin (deterministic, seed=1).
Export: magic 0x53504C31, d=64, F=192, C=10; float32 mean[F], inv_std[F], W[F,C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53504C31  # "SPL1"
D_IN, F, C = 64, 192, 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def expand_features(X):
    """X: (n, 64) uint8 -> (n, 192) float32"""
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.empty((n, F), dtype=np.float32)
    # 0-63: raw pixels
    feats[:, :64] = Xf
    # 64-79: 2x2 block sums (16 blocks)
    idx = 64
    for by in range(0, 8, 2):
        for bx in range(0, 8, 2):
            feats[:, idx] = (Xf[:, by*8 + bx] + Xf[:, by*8 + bx+1] +
                             Xf[:, (by+1)*8 + bx] + Xf[:, (by+1)*8 + bx+1])
            idx += 1
    # 80-135: horizontal adjacent products (8 rows * 7 = 56)
    for y in range(8):
        for x in range(7):
            i1, i2 = y*8 + x, y*8 + x + 1
            feats[:, idx] = Xf[:, i1] * Xf[:, i2]
            idx += 1
    # 136-191: vertical adjacent products (7 rows * 8 = 56)
    for y in range(7):
        for x in range(8):
            i1, i2 = y*8 + x, (y+1)*8 + x
            feats[:, idx] = Xf[:, i1] * Xf[:, i2]
            idx += 1
    assert idx == F
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D_IN and card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D_IN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    Z = expand_features(X)
    # Normalize features
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    inv_std = 1.0 / std
    Z = (Z - mean) * inv_std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, F, C; mean[F], inv_std[F], W[F,C], b[C] (all float32 LE)
    out = struct.pack("<4i", MAGIC, D_IN, F, C)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-spatial-linear inference: ./infer weights.bin in.rec N
 * Input: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9.
 * Weights format: magic(0x53504C31), d=64, F=192, C=10; float32 mean[F], inv_std[F], W[F,C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define D_IN 64
#define F 192
#define C 10
#define MAGIC 0x53504C31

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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC || hd[1] != D_IN || hd[2] != F || hd[3] != C) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    size_t expected = 16 + (size_t)F * 4 * 2 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + F;
    const float *W = inv_std + F;
    const float *b = W + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[F], scores[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D_IN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D_IN); return 3; }

        // Convert to float once
        float px[D_IN];
        for (int j = 0; j < D_IN; j++) px[j] = (float)xi[j];

        // 0-63: raw pixels
        for (int j = 0; j < 64; j++) feat[j] = px[j];

        // 64-79: 2x2 block sums
        int idx = 64;
        for (int by = 0; by < 8; by += 2) {
            for (int bx = 0; bx < 8; bx += 2) {
                feat[idx++] = px[by*8 + bx] + px[by*8 + bx+1] +
                              px[(by+1)*8 + bx] + px[(by+1)*8 + bx+1];
            }
        }
        // 80-135: horizontal adjacent products
        for (int y = 0; y < 8; y++) {
            for (int x_ = 0; x_ < 7; x_++) {
                int i1 = y*8 + x_, i2 = y*8 + x_ + 1;
                feat[idx++] = px[i1] * px[i2];
            }
        }
        // 136-191: vertical adjacent products
        for (int y = 0; y < 7; y++) {
            for (int x_ = 0; x_ < 8; x_++) {
                int i1 = y*8 + x_, i2 = (y+1)*8 + x_;
                feat[idx++] = px[i1] * px[i2];
            }
        }

        // Normalize and classify
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < F; f++) {
            float z = (feat[f] - mean[f]) * inv_std[f];
            if (z != 0.0f) {
                const float *wf = W + (size_t)f * C;
                for (int c = 0; c < C; c++) scores[c] += z * wf[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```