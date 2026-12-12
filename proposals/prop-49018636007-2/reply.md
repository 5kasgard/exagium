```hypothesis
Family: label-poly2 (degree-2 polynomial logistic regression with feature hashing).
Why: Adult income depends strongly on feature interactions (e.g., education×occupation, marital-status×sex) that a linear model misses. Hashing all 91 column pairs to a fixed 4096-bucket table adds ~32 KB and ~91 hash lookups per record, keeping inference fast while capturing pairwise effects.
Failure signal: Dev accuracy ≤ 0.855 (no meaningful gain over label-linear's 0.8524).
```
```python
"""label-poly2: Polynomial logistic regression (degree 2) with feature hashing.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic=0x504F4C32 ('POL2'), d (int32), HASH_SIZE (int32), C (int32)
  linear[d][256][C] float32, cross[HASH_SIZE][C] float32, bias[C] float32
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
HASH_SIZE = 4096
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def splitmix32(x):
    x = (x + 0x9e3779b9) & 0xFFFFFFFF
    x = (x ^ (x >> 16)) * 0x21f0aaad & 0xFFFFFFFF
    x = (x ^ (x >> 16)) * 0x735a2d97 & 0xFFFFFFFF
    x = x ^ (x >> 16)
    return x


def hash_pair(j1, v1, j2, v2, mod):
    key = ((j1 * 256 + v1) << 16) | (j2 * 256 + v2)
    return splitmix32(key) % mod


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]

    # All 91 column pairs
    pairs = [(j1, j2) for j1 in range(d) for j2 in range(j1 + 1, d)]

    rng = np.random.default_rng(SEED)
    lin = (rng.uniform(-0.01, 0.01, (d, 256, C)) * math.sqrt(6.0 / 256)).astype(np.float32)
    cross = (rng.uniform(-0.01, 0.01, (HASH_SIZE, C)) * math.sqrt(6.0 / HASH_SIZE)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    # Adam state
    params = [lin, cross, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(idx)

            # Forward
            scores = np.tile(bias, (B, 1))  # (B, C)
            for j in range(d):
                scores += lin[j, xb[:, j], :]
            for j1, j2 in pairs:
                v1 = xb[:, j1].astype(np.uint32)
                v2 = xb[:, j2].astype(np.uint32)
                key = ((j1 * 256 + v1) << 16) | (j2 * 256 + v2)
                key = (key + 0x9e3779b9) & 0xFFFFFFFF
                key = (key ^ (key >> 16)) * 0x21f0aaad & 0xFFFFFFFF
                key = (key ^ (key >> 16)) * 0x735a2d97 & 0xFFFFFFFF
                key = key ^ (key >> 16)
                h = key % HASH_SIZE
                scores += cross[h, :]

            # Softmax + gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores, dtype=np.float32)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dscores = (probs / B).astype(np.float32)  # (B, C)

            # Gradients
            lin_grad = np.zeros_like(lin)
            cross_grad = np.zeros_like(cross)
            bias_grad = dscores.sum(axis=0)

            for j in range(d):
                for c in range(C):
                    np.add.at(lin_grad[j, :, c], xb[:, j], dscores[:, c])

            for j1, j2 in pairs:
                v1 = xb[:, j1].astype(np.uint32)
                v2 = xb[:, j2].astype(np.uint32)
                key = ((j1 * 256 + v1) << 16) | (j2 * 256 + v2)
                key = (key + 0x9e3779b9) & 0xFFFFFFFF
                key = (key ^ (key >> 16)) * 0x21f0aaad & 0xFFFFFFFF
                key = (key ^ (key >> 16)) * 0x735a2d97 & 0xFFFFFFFF
                key = key ^ (key >> 16)
                h = key % HASH_SIZE
                for c in range(C):
                    np.add.at(cross_grad[:, c], h, dscores[:, c])

            # L2 regularization
            lin_grad += L2 * lin
            cross_grad += L2 * cross

            grads = [lin_grad, cross_grad, bias_grad]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<4i", 0x504F4C32, d, HASH_SIZE, C)
    out += lin.astype("<f4").tobytes()
    out += cross.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class index.
 * Weights format (little-endian):
 *   magic=0x504F4C32, d, HASH_SIZE, C (int32 each)
 *   linear[d][256][C] float32, cross[HASH_SIZE][C] float32, bias[C] float32
 */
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

static inline uint32_t splitmix32(uint32_t x) {
    x += 0x9e3779b9;
    x = (x ^ (x >> 16)) * 0x21f0aaad;
    x = (x ^ (x >> 16)) * 0x735a2d97;
    x = x ^ (x >> 16);
    return x;
}

static inline uint32_t hash_pair(int j1, int v1, int j2, int v2, uint32_t mod) {
    uint32_t key = ((j1 * 256 + v1) << 16) | (j2 * 256 + v2);
    return splitmix32(key) % mod;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], HASH_SIZE = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)HASH_SIZE * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *lin = (const float *)(hd + 4);
    const float *cross = lin + (long)d * 256 * C;
    const float *bias = cross + (long)HASH_SIZE * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        for (int j = 0; j < d; j++) {
            const float *w = lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        for (int j1 = 0; j1 < d - 1; j1++) {
            for (int j2 = j1 + 1; j2 < d; j2++) {
                uint32_t h = hash_pair(j1, xi[j1], j2, xi[j2], HASH_SIZE);
                const float *w = cross + (long)h * C;
                for (int c = 0; c < C; c++) scores[c] += w[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```