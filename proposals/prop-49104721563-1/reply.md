```hypothesis
Family: label-hashngram – a linear model on hashed positional n-grams (n=1..4) with a fixed-size feature table.
Why it should work: Character-level language modeling benefits from subword patterns; hashing n-grams with position gives a fast, sparse linear model that captures local context without the sparsity of full n-gram tables. It is essentially a fastText-style bag-of-ngrams classifier, which often beats smoothed n-gram models on small contexts.
Failure signal: If dev accuracy ≤ 0.5157 (label-kn) or inference cost exceeds label-kn by a large margin, the hypothesis is wrong.
```

```python
import json, struct, sys, math
import numpy as np

# Hyperparameters (chosen on tuning split)
D = 200000          # feature dimension (hash table size)
N_GRAM_MAX = 4      # max n-gram length
SEED = 12345
LR = 0.02
L2 = 1e-5
BATCH = 128
EPOCHS = 8
HASH_SEED = 0x811c9dc5
FNV_PRIME = 0x01000193

def fnv1a_hash(data, seed=HASH_SEED):
    h = seed
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFF
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_ngrams(context, n_max):
    """Return list of (position, ngram_bytes) for all n=1..n_max."""
    grams = []
    L = len(context)
    for n in range(1, n_max + 1):
        for pos in range(L - n + 1):
            # prepend position as a single byte
            grams.append(bytes([pos]) + context[pos:pos + n])
    return grams

def main():
    card = json.load(open(sys.argv[1]))
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    C = card["classes"]
    n = len(X_recs)
    assert n == len(y)

    # Precompute hashed indices for each training example
    print("Extracting n-grams...", file=sys.stderr)
    all_indices = []
    for rec in X_recs:
        grams = extract_ngrams(rec, N_GRAM_MAX)
        indices = [fnv1a_hash(g) % D for g in grams]
        all_indices.append(indices)

    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, size=(D, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    # Adam state
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for start in range(0, n, BATCH):
            idx = order[start:start + BATCH]
            grad_W = np.zeros_like(W)
            grad_b = np.zeros_like(b)
            for i in idx:
                indices = all_indices[i]
                scores = b.copy()
                for ind in indices:
                    scores += W[ind]
                # stable softmax
                scores -= scores.max()
                exp_scores = np.exp(scores)
                probs = exp_scores / exp_scores.sum()
                probs[y[i]] -= 1.0
                for ind in indices:
                    grad_W[ind] += probs
                grad_b += probs
            batch_sz = len(idx)
            grad_W /= batch_sz
            grad_b /= batch_sz
            grad_W += L2 * W

            t += 1
            # Adam update for W
            mW = 0.9 * mW + 0.1 * grad_W
            vW = 0.999 * vW + 0.001 * grad_W * grad_W
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            # Adam update for b
            mb = 0.9 * mb + 0.1 * grad_b
            vb = 0.999 * vb + 0.001 * grad_b * grad_b
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)

    # Save weights
    # Format: magic, D, C, N_GRAM_MAX, HASH_SEED, FNV_PRIME, then W (D*C float32), then b (C float32)
    magic = 0x484E474C  # "HNGL"
    header = struct.pack("<6I", magic, D, C, N_GRAM_MAX, HASH_SEED, FNV_PRIME)
    body = W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Hash n-gram linear model for next-character prediction.
 * ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index). */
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

static uint32_t fnv1a_hash(const unsigned char *data, size_t len, uint32_t seed) {
    uint32_t h = seed;
    for (size_t i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x484E474C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], C = hd[2], N_GRAM_MAX = hd[3];
    uint32_t HASH_SEED = hd[4], FNV_PRIME = hd[5];
    long expected = 24 + 4L * D * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    const float *W = (const float *)(hd + 6);
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        // initialize with bias
        for (int c = 0; c < C; c++) scores[c] = b[c];
        // iterate n-grams
        for (int n = 1; n <= N_GRAM_MAX; n++) {
            for (int p = 0; p <= 16 - n; p++) {
                // hash: position byte + n bytes
                unsigned char buf[5]; // max n=4 + pos = 5
                buf[0] = (unsigned char)p;
                memcpy(buf + 1, xi + p, n);
                uint32_t h = fnv1a_hash(buf, n + 1, HASH_SEED);
                int idx = h % D;
                const float *wrow = W + (long)idx * C;
                for (int c = 0; c < C; c++) scores[c] += wrow[c];
            }
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```