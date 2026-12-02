```hypothesis
The label-hashed-ngram-linear family represents each 16-byte context as a bag of hashed n-grams (lengths 1–4, position-aware) and learns a multinomial logistic regression on these features via Adagrad. This captures variable-length character patterns without Kneser-Ney’s fixed discounting, while the hashing trick (65536 bins) keeps the model small (~17 MB) and inference fast (≈58 hash lookups + 58×65 adds per item). It should exceed Kneser-Ney’s 0.5157 dev accuracy because it directly optimizes next-character likelihood on the same context. If dev accuracy stays below 0.50, hash collisions or insufficient n-gram order are the likely bottlenecks.
```

```python
import json, math, struct, sys

import numpy as np

HASH_SIZE = 65536
NGRAM_MAX = 4
SEED = 1
LR = 0.1
BATCH = 64
EPOCHS = 20
MAGIC = 0x484E474C  # "HNGL"

def fnv1a_32(data: bytes, seed: int = 0x811c9dc5) -> int:
    h = seed
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(context: bytes) -> np.ndarray:
    """Return array of 58 feature indices (uint32) for one 16-byte context."""
    feats = []
    for n in range(1, NGRAM_MAX + 1):
        for start in range(0, 17 - n):
            gram = bytes([start]) + context[start:start + n]
            feats.append(fnv1a_32(gram) % HASH_SIZE)
    return np.array(feats, dtype=np.uint32)

def main():
    card = json.load(open(sys.argv[1]))
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # Precompute features for all examples
    features = np.empty((n, 58), dtype=np.uint32)
    for i in range(n):
        features[i] = extract_features(X[i].tobytes())

    # Split last 20% for tuning (not used for final training, but we could early-stop)
    tune_start = int(0.8 * n)
    train_idx = np.arange(tune_start)
    # tune_idx = np.arange(tune_start, n)  # unused in this fixed-hyperparam run

    rng = np.random.default_rng(SEED)
    W = (rng.normal(0, 0.01, (HASH_SIZE, C))).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)
    v_W = np.zeros_like(W)
    v_b = np.zeros_like(bias)

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(train_idx)
        for s in range(0, len(train_idx), BATCH):
            idx = order[s:s + BATCH]
            feat = features[idx]                     # (B, 58)
            W_batch = W[feat]                        # (B, 58, C)
            logits = W_batch.sum(axis=1) + bias      # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            yy = y[idx]
            grad_logits = probs
            grad_logits[np.arange(len(yy)), yy] -= 1.0
            grad_logits /= len(yy)

            # Bias update (Adagrad)
            grad_b = grad_logits.sum(axis=0)
            v_b += grad_b * grad_b
            bias -= LR * grad_b / (np.sqrt(v_b) + 1e-8)

            # Weight update: sum gradients per unique feature index
            flat_feat = feat.reshape(-1)
            flat_grad = np.repeat(grad_logits, 58, axis=0)
            unique_feat, inv = np.unique(flat_feat, return_inverse=True)
            summed_grad = np.zeros((len(unique_feat), C), dtype=np.float32)
            np.add.at(summed_grad, inv, flat_grad)
            v_W[unique_feat] += summed_grad * summed_grad
            W[unique_feat] -= LR * summed_grad / (np.sqrt(v_W[unique_feat]) + 1e-8)

    # Save weights
    out = struct.pack("<4I", MAGIC, HASH_SIZE, NGRAM_MAX, C)
    out += W.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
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

static uint32_t fnv1a_32(const unsigned char *data, size_t len, uint32_t seed) {
    uint32_t h = seed;
    for (size_t i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193u;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x484E474C) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t HASH_SIZE = hd[1];
    uint32_t NGRAM_MAX = hd[2];
    uint32_t C = hd[3];
    if (C != 65 || NGRAM_MAX != 4) { fprintf(stderr, "unexpected card params\n"); return 3; }
    size_t expected = 16 + (size_t)HASH_SIZE * C * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *bias = W + (size_t)HASH_SIZE * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    unsigned char gram[1 + 4];  // max ngram length 4 + position byte

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memcpy(scores, bias, C * sizeof(float));
        for (uint32_t n = 1; n <= NGRAM_MAX; n++) {
            for (uint32_t start = 0; start + n <= 16; start++) {
                gram[0] = (unsigned char)start;
                memcpy(gram + 1, xi + start, n);
                uint32_t h = fnv1a_32(gram, 1 + n, 0x811c9dc5u) % HASH_SIZE;
                const float *w = W + (size_t)h * C;
                for (uint32_t c = 0; c < C; c++) scores[c] += w[c];
            }
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```