```hypothesis
Family: label-hash — linear model on hashed n-gram features (unigrams, bigrams, trigrams) with a fixed hash table.
Why: Character-level language modeling benefits from n-gram statistics; hashing lets us capture interactions without blowing up memory. A linear model on hashed n-grams should outperform pure one-hot linear (label-linear) by modeling local context, while staying faster and smaller than GBDT.
Failure signal: If dev accuracy ≤ 0.3375 (label-linear) or inference cost exceeds label-linear by >2×, the family does not meet its goal.
```

```python
"""label-hash: linear model on hashed n-grams (up to trigrams) for fixed-byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic(0x48415348), H, C, max_ngram, d, float32[H*C] row-major.
H = 2^16 = 65536 hash buckets. Features: always-on bias (idx 0), plus hashed n-grams with position+order.
Adam lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=1e-4, batch=64, samples=600000."""
import json, math, struct, sys

import numpy as np

HASH_SIZE = 1 << 16          # 65536
MAX_NGRAM = 3                # unigrams, bigrams, trigrams
SEED = 1
LR = 0.1
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
WD = 1e-4
BATCH = 64
SAMPLES = 600000
MAGIC = 0x48415348           # "HASH"

FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash_ngram(ngram_bytes, pos, order):
    """64-bit FNV-1a, then mix pos and order, return 32-bit index."""
    h = FNV_OFFSET
    for b in ngram_bytes:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    h ^= pos
    h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    h ^= order
    h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return (h >> 32) ^ (h & 0xFFFFFFFF)  # fold to 32 bits, then mod in caller

def get_features(x, d):
    """Return list of feature indices for one example (16 bytes). Always includes bias at 0."""
    feats = [0]  # bias
    for order in range(1, MAX_NGRAM + 1):
        for i in range(d - order + 1):
            ngram = x[i:i+order]
            h = hash_ngram(ngram, i, order)
            feats.append(1 + (h % (HASH_SIZE - 1)))  # 1..HASH_SIZE-1, 0 reserved for bias
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Precompute features for all examples (list of lists of ints)
    print("Extracting features...", file=sys.stderr)
    all_feats = [get_features(X[i], d) for i in range(n)]

    # Initialize weights and Adam state
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, size=(HASH_SIZE, C)).astype(np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)

    steps_per_epoch = math.ceil(n / BATCH)
    max_steps = math.ceil(SAMPLES / BATCH)
    t = 0

    print(f"Training: n={n}, C={C}, H={HASH_SIZE}, steps={max_steps}", file=sys.stderr)
    for epoch in range(1, 1000):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            # Accumulate gradients per feature
            grad_dict = {}
            for i in idx:
                feats = all_feats[i]
                # logits = sum W[f]
                logits = np.sum(W[feats], axis=0)  # (C,)
                # softmax
                logits -= logits.max()
                exp_logits = np.exp(logits, dtype=np.float32)
                probs = exp_logits / exp_logits.sum()
                probs[y[i]] -= 1.0
                probs /= len(idx)  # average over minibatch
                for f in feats:
                    if f in grad_dict:
                        grad_dict[f] += probs
                    else:
                        grad_dict[f] = probs.copy()
            # Adam update for seen features
            t += 1
            lr_t = LR * math.sqrt(1 - BETA2**t) / (1 - BETA1**t)
            for f, g in grad_dict.items():
                g += WD * W[f]  # weight decay
                m[f] = BETA1 * m[f] + (1 - BETA1) * g
                v[f] = BETA2 * v[f] + (1 - BETA2) * g * g
                W[f] -= lr_t * m[f] / (np.sqrt(v[f]) + EPS)
        if t >= max_steps:
            break

    # Write weights
    header = struct.pack("<5i", MAGIC, HASH_SIZE, C, MAX_NGRAM, d)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(W.astype("<f4").tobytes())
    print("Done.", file=sys.stderr)

if __name__ == "__main__":
    main()
```

```c
/* label-hash inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index.
 * Weights format: magic(0x48415348), H, C, max_ngram, d, float32[H*C] row-major. */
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

/* 64-bit FNV-1a, same as Python */
static uint32_t hash_ngram(const unsigned char *ngram, int ngram_len, int pos, int order) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < ngram_len; i++) {
        h ^= ngram[i];
        h *= 1099511628211ULL;
    }
    h ^= (uint64_t)pos;
    h *= 1099511628211ULL;
    h ^= (uint64_t)order;
    h *= 1099511628211ULL;
    uint32_t folded = (uint32_t)(h >> 32) ^ (uint32_t)h;
    return folded;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x48415348) { fprintf(stderr, "bad weights\n"); return 3; }
    int H = hd[1], C = hd[2], max_ngram = hd[3], d = hd[4];
    if (C < 1 || C > 256 || d != 16 || max_ngram != 3 || H != 65536) {
        fprintf(stderr, "bad weights params\n"); return 3;
    }
    long expected = 20 + 4L * (long)H * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 5);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* bias (index 0) */
        for (int c = 0; c < C; c++) scores[c] = W[c];
        /* n-grams */
        for (int order = 1; order <= max_ngram; order++) {
            for (int j = 0; j <= d - order; j++) {
                uint32_t h = hash_ngram(xi + j, order, j, order);
                int idx = 1 + (h % (H - 1));  // 1..H-1
                const float *w = W + (long)idx * C;
                for (int c = 0; c < C; c++) scores[c] += w[c];
            }
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```