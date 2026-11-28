```hypothesis
Family: label-hash (linear model with hashed n-gram features).
Why: The task is character-level language modeling with 16-byte context. Label-linear uses only position-specific unigrams (16×256 one-hot). Adding bigram features captures local character interactions (e.g., "th", "he") which are crucial for English text. Feature hashing into a fixed bucket array (B=2048) keeps the model small and inference fast (31 sparse additions per example vs 16 dense in label-linear). The linear model on hashed unigrams+bigrams should exceed label-linear accuracy while remaining very fast.
Failure signal: If dev accuracy ≤ 0.3375 (label-linear) or instructions/item ≥ 2× label-linear, the family does not meet the goal.
```

```python
"""Hash n-gram linear model for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Features: 16 unigrams (position, byte) + 15 bigrams (position, byte, next_byte) hashed into B=2048 buckets.
Linear softmax with Adam (lr=3e-3, L2=1e-4), minibatch 64, up to 100 epochs or 600k samples.
Exported weights: magic 0x48415348, d=16, B=2048, C=65; float32 W[B][C], b[C] (row-major)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
B = 2048            # hash buckets (power of two)
BASE = 257          # hash base (prime > 256)
MASK = B - 1
MAGIC = 0x48415348  # "HASH"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash_features(x):  # x: (n, 16) uint8 -> (n, 31) int32 indices
    n = x.shape[0]
    idx = np.empty((n, 31), dtype=np.int32)
    # unigrams: positions 0..15
    for j in range(16):
        idx[:, j] = (j * BASE + x[:, j]) & MASK
    # bigrams: positions 0..14
    for j in range(15):
        idx[:, 16 + j] = (j * BASE * BASE + x[:, j] * BASE + x[:, j + 1]) & MASK
    return idx

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # feature indices for all examples
    feat_idx = hash_features(X)  # (n, 31)

    rng = np.random.default_rng(SEED)
    W = rng.uniform(-1, 1, (B, C)).astype(np.float32) * math.sqrt(6.0 / B)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            fi = feat_idx[idx]          # (batch, 31)
            yy = y[idx]
            # gather scores: sum over 31 features
            scores = b.copy()
            for k in range(31):
                scores += W[fi[:, k]]
            g = softmax_grad(scores, yy)  # (batch, C)
            # gradients
            gW = np.zeros_like(W)
            gb = g.sum(axis=0)
            for k in range(31):
                np.add.at(gW, fi[:, k], g)
            gW += L2 * W
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    out = struct.pack("<4i", MAGIC, X.shape[1], B, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Hash n-gram linear model inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: one byte class index (argmax).
 * Weights format: magic 0x48415348, d=16, B, C; float32 W[B][C] row-major, float32 b[C]. */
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
    if (nw < 16 || hd[0] != 0x48415348) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], B = hd[2], C = hd[3];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)B * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)B * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    const int BASE = 257;
    const int MASK = B - 1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, b, C * sizeof(float));
        // unigrams
        for (int j = 0; j < 16; j++) {
            int idx = (j * BASE + xi[j]) & MASK;
            const float *row = W + (long)idx * C;
            for (int c = 0; c < C; c++) scores[c] += row[c];
        }
        // bigrams
        for (int j = 0; j < 15; j++) {
            int idx = (j * BASE * BASE + xi[j] * BASE + xi[j + 1]) & MASK;
            const float *row = W + (long)idx * C;
            for (int c = 0; c < C; c++) scores[c] += row[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```