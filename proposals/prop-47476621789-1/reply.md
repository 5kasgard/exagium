```hypothesis
Hashed N-gram Linear (label-hashngram): a linear model over hashed n-grams (orders 1–5) of the 16-byte context. Each n-gram (with order and position) is hashed into a large bucket array (2^18 buckets) using FNV-1a; a weight vector per bucket per class is learned with Adam. This captures variable-length context patterns like Kneser-Ney but with a discriminative linear model trained end-to-end, allowing it to fit complex interactions while keeping inference fast (only hash lookups and additions). If dev accuracy does not exceed 0.5157 (label-kn) or if inference cost per item is significantly higher, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# hyperparameters (fixed, no tuning on the tuning split for simplicity)
BUCKETS = 1 << 18          # 262144
ORDERS = (1, 2, 3, 4, 5)   # n-gram orders
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 25

# FNV-1a 64-bit constants
FNV_OFFSET = 0xcbf29ce484222325
FNV_PRIME = 0x100000001b3
MASK64 = 0xFFFFFFFFFFFFFFFF

def fnv1a_64(bytes_list):
    h = FNV_OFFSET
    for b in bytes_list:
        h ^= b
        h = (h * FNV_PRIME) & MASK64
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # read training data
    X_bytes = [r for r in records(sys.argv[2])]
    y_list = [r[0] for r in records(sys.argv[3])]
    n = len(X_bytes)
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d)
    y = np.array(y_list, dtype=np.int64)

    # precompute bucket lists for each training example
    rng = np.random.default_rng(SEED)
    bucket_lists = []
    for i in range(n):
        ctx = X[i]
        buckets = []
        for L in ORDERS:
            for start in range(0, d - L + 1):
                # hash = fnv1a([L, start] + ctx[start:start+L])
                h = fnv1a_64([L, start] + list(ctx[start:start+L]))
                buckets.append(int(h & (BUCKETS - 1)))
        bucket_lists.append(np.array(buckets, dtype=np.int32))

    # initialize weights and Adam moments
    W = (rng.normal(0, 0.01, size=(BUCKETS, C))).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    m_W = np.zeros_like(W)
    v_W = np.zeros_like(W)
    m_b = np.zeros_like(b)
    v_b = np.zeros_like(b)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_size = len(idx)
            # accumulate gradients per bucket (sparse)
            grad_W_dict = {}
            grad_b = np.zeros(C, dtype=np.float32)
            for ex in idx:
                buckets = bucket_lists[ex]
                # compute scores
                scores = b.copy()
                for buck in buckets:
                    scores += W[buck]
                # softmax
                scores -= scores.max()
                exp_scores = np.exp(scores)
                probs = exp_scores / exp_scores.sum()
                # gradient: probs - one_hot
                target = y[ex]
                probs[target] -= 1.0
                # accumulate
                for buck in buckets:
                    if buck in grad_W_dict:
                        grad_W_dict[buck] += probs
                    else:
                        grad_W_dict[buck] = probs.copy()
                grad_b += probs
            # Adam update for buckets that received gradients
            t += 1
            lr_t = LR * (math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t))
            for buck, g in grad_W_dict.items():
                g += L2 * W[buck]          # L2 regularization
                m_W[buck] = beta1 * m_W[buck] + (1 - beta1) * g
                v_W[buck] = beta2 * v_W[buck] + (1 - beta2) * g * g
                W[buck] -= lr_t * m_W[buck] / (np.sqrt(v_W[buck]) + eps)
            # bias update
            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * grad_b * grad_b
            b -= lr_t * m_b / (np.sqrt(v_b) + eps)

    # write weights.bin
    # magic: 0x484E474C ("HNGL")
    magic = 0x484E474C
    out = struct.pack("<4i", magic, d, BUCKETS, C)
    out += b.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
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

// FNV-1a 64-bit
static uint64_t fnv1a_64(const unsigned char *data, int len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x484E474C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1];
    int buckets = hd[2];
    int C = hd[3];
    if (d != 16 || C != 65 || buckets != (1 << 18)) { fprintf(stderr, "unexpected dims\n"); return 3; }
    // weights layout: bias[C], W[buckets][C]
    const float *bias = (const float *)(hd + 4);
    const float *W = bias + C;
    long expected = 16 + 4L * (C + (long)buckets * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // initialize with bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        // orders 1..5
        for (int L = 1; L <= 5; L++) {
            for (int start = 0; start <= d - L; start++) {
                unsigned char ngram[2 + 16]; // max L=5, so 2+5=7, but allocate 18 for safety
                ngram[0] = (unsigned char)L;
                ngram[1] = (unsigned char)start;
                memcpy(ngram + 2, xi + start, L);
                uint64_t h = fnv1a_64(ngram, 2 + L);
                int bucket = (int)(h & (buckets - 1));
                const float *wrow = W + (long)bucket * C;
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