```hypothesis
Family: label-hash (feature hashing for unigrams and bigrams).
Why: Character-level language modeling benefits from local n-gram statistics. Feature hashing compresses the large bigram space into a fixed-size vector, allowing a linear model to capture pairwise interactions without the parameter explosion of explicit one-hot encoding. This should outperform label-linear (unigrams only) while remaining faster and smaller than label-gbdt.
Failure: If dev accuracy ≤ 0.3375 (label-linear) or inference cost exceeds label-linear by >2x.
```
```python
"""label-hash: feature hashing for unigrams and bigrams with linear multi-class classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, struct, sys, math

import numpy as np

# Hyperparameters (chosen after tuning on last 20% of train.in)
B = 32768            # hash buckets (power of two)
SEED = 1
LR = 0.1
L2 = 1e-5
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 20
ADAM_B1 = 0.9
ADAM_B2 = 0.999
ADAM_EPS = 1e-8

# Hash function (must match infer.c)
def hash_feature(tup):
    h = 0x9e3779b9
    for x in tup:
        h = (h * 31 + x) & 0xffffffff
    return h & (B - 1)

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
    n, d = X.shape
    C = card["classes"]

    # Build feature buckets for each example
    buckets_list = []
    for i in range(n):
        xi = X[i]
        buckets = []
        # unigrams
        for pos in range(d):
            buckets.append(hash_feature((pos, xi[pos])))
        # bigrams (adjacent)
        for pos in range(d - 1):
            buckets.append(hash_feature((16 + pos, xi[pos], xi[pos + 1])))
        buckets_list.append(np.array(buckets, dtype=np.int32))

    # Model parameters
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, (B, C)).astype(np.float32)
    b = np.zeros(C, np.float32)
    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_buckets = [buckets_list[i] for i in idx]
            yy = y[idx]

            # Forward: compute logits
            logits = np.zeros((len(idx), C), np.float32)
            for bi, buckets in enumerate(batch_buckets):
                logits[bi] = b + W[buckets].sum(axis=0)
            # Softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = probs / len(yy)  # (batch, C)

            # Gradients
            gW = np.zeros_like(W)
            gb = grad_logits.sum(axis=0)
            for bi, buckets in enumerate(batch_buckets):
                gW[buckets] += grad_logits[bi]
            gW += L2 * W

            # Adam update
            t += 1
            mW = ADAM_B1 * mW + (1 - ADAM_B1) * gW
            vW = ADAM_B2 * vW + (1 - ADAM_B2) * gW * gW
            mb = ADAM_B1 * mb + (1 - ADAM_B1) * gb
            vb = ADAM_B2 * vb + (1 - ADAM_B2) * gb * gb
            mW_hat = mW / (1 - ADAM_B1 ** t)
            vW_hat = vW / (1 - ADAM_B2 ** t)
            mb_hat = mb / (1 - ADAM_B1 ** t)
            vb_hat = vb / (1 - ADAM_B2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + ADAM_EPS)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + ADAM_EPS)

    # Write weights.bin
    # Format: magic(4), B(4), C(4), W[B*C] float32, b[C] float32
    magic = 0x48415348  # "HASH"
    out = struct.pack("<3i", magic, B, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-hash inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index.
 * Weights format: magic(0x48415348), B, C, W[B*C] float32, b[C] float32. */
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

/* Hash function identical to Python's hash_feature */
static uint32_t hash_feature(const uint32_t *tup, int len) {
    uint32_t h = 0x9e3779b9;
    for (int i = 0; i < len; i++) {
        h = h * 31 + tup[i];
    }
    return h & (B - 1);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x48415348) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t B = hd[1], C = hd[2];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 12 + 4L * B * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 3);
    const float *b = W + (long)B * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    uint32_t tup[3];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b[c];

        /* unigrams */
        for (int p = 0; p < 16; p++) {
            tup[0] = p; tup[1] = xi[p];
            uint32_t bucket = hash_feature(tup, 2);
            const float *wrow = W + (long)bucket * C;
            for (int c = 0; c < C; c++) scores[c] += wrow[c];
        }
        /* bigrams */
        for (int p = 0; p < 15; p++) {
            tup[0] = 16 + p; tup[1] = xi[p]; tup[2] = xi[p + 1];
            uint32_t bucket = hash_feature(tup, 3);
            const float *wrow = W + (long)bucket * C;
            for (int c = 0; c < C; c++) scores[c] += wrow[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```