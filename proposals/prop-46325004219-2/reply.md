```hypothesis
The label-hash-ngram family uses a linear model on hashed 1-gram and 2-gram features (position + byte, and position + adjacent byte pair). This captures local character interactions crucial for next-character prediction without the memory cost of full n-gram tables. It should beat label-linear (0.3375) because bigrams provide strong contextual signals in text. If it fails to beat label-linear, it may be due to hash collisions or insufficient feature capacity.
```
```python
"""Hash n-gram linear family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Features: 1-grams (position, byte) and 2-grams (position, byte, byte) hashed into a fixed table.
Linear model with Adam, L2, deterministic seed."""
import json, math, struct, sys

import numpy as np

FEATURE_SIZE = 32768   # 2^15
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 10
MAGIC = 0x484E4731  # 'HNG1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash1(pos, byte, mod):
    return (pos * 256 + byte) % mod

def hash2(pos, b1, b2, mod):
    return (pos * 65536 + b1 * 256 + b2) % mod

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = [r for r in records(sys.argv[2])]
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 16
    n = len(X_bytes)
    assert all(len(x) == d for x in X_bytes)

    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, (FEATURE_SIZE, C)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    # Precompute 1-gram hashes
    h1 = np.zeros((d, 256), dtype=np.int32)
    for p in range(d):
        for bval in range(256):
            h1[p, bval] = hash1(p, bval, FEATURE_SIZE)
    # Precompute 2-gram hashes
    h2 = np.zeros((d-1, 256, 256), dtype=np.int32)
    for p in range(d-1):
        for b1 in range(256):
            for b2 in range(256):
                h2[p, b1, b2] = hash2(p, b1, b2, FEATURE_SIZE)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            batch_size = len(idx)
            scores = np.tile(b, (batch_size, 1))
            # accumulate features
            for i, ex_idx in enumerate(idx):
                x = X_bytes[ex_idx]
                # 1-grams
                for p in range(d):
                    f = h1[p, x[p]]
                    scores[i] += W[f]
                # 2-grams
                for p in range(d-1):
                    f = h2[p, x[p], x[p+1]]
                    scores[i] += W[f]
            # softmax and gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            yy = y[idx]
            probs[np.arange(batch_size), yy] -= 1.0
            grad = probs / batch_size  # (batch, C)

            # gradients for W and b
            gW = np.zeros_like(W)
            gb = grad.sum(axis=0)
            for i, ex_idx in enumerate(idx):
                x = X_bytes[ex_idx]
                for p in range(d):
                    f = h1[p, x[p]]
                    gW[f] += grad[i]
                for p in range(d-1):
                    f = h2[p, x[p], x[p+1]]
                    gW[f] += grad[i]
            gW += L2 * W

            t += 1
            # Adam update for W
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW * gW
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            # Adam update for b
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)

    # Write weights
    out = struct.pack("<3i", MAGIC, FEATURE_SIZE, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Hash n-gram linear inference: ./infer weights.bin in.rec N
 * Input records: 16 bytes each. Output: one byte class index per record. */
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

static inline uint32_t hash1(int pos, int byte, int mod) {
    return (pos * 256 + byte) % mod;
}
static inline uint32_t hash2(int pos, int b1, int b2, int mod) {
    return (pos * 65536 + b1 * 256 + b2) % mod;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x484E4731) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C < 1 || C > 256 || nw != 12 + 4L * ((long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 3);
    const float *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memcpy(scores, b, C * sizeof(float));
        // 1-grams
        for (int p = 0; p < 16; p++) {
            uint32_t f = hash1(p, xi[p], F);
            const float *w = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }
        // 2-grams
        for (int p = 0; p < 15; p++) {
            uint32_t f = hash2(p, xi[p], xi[p+1], F);
            const float *w = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```