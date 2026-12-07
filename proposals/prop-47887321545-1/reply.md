```hypothesis
Family: label-ngram-linear (linear model on hashed n-gram features up to order 3).
Why: Character-level language modeling benefits from n-gram statistics; a discriminative linear model on hashed n-grams captures these efficiently without the overhead of smoothing. The fixed 16-byte context yields few n-grams, making hashing collision rate low.
Failure: If dev accuracy is below 0.45 or inference cost exceeds label-linear by >2x, the approach is not competitive.
```

```python
import json, math, struct, sys

import numpy as np

MAX_ORDER = 3
FEATURE_SIZE = 32768
SEED = 1
LR = 0.01
L2 = 1e-5
BATCH = 64
EPOCHS = 20

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def ngram_indices(context, max_order, feature_size):
    indices = []
    n = len(context)
    for order in range(1, max_order+1):
        for start in range(0, n - order + 1):
            ngram = context[start:start+order]
            h = 2166136261
            for b in ngram:
                h ^= b
                h = (h * 16777619) & 0xFFFFFFFF
            indices.append(h % feature_size)
    return indices

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    n = len(X_recs)
    all_indices = [ngram_indices(rec, MAX_ORDER, FEATURE_SIZE) for rec in X_recs]
    y = np.array([r[0] for r in y_recs], dtype=np.int64)

    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, (FEATURE_SIZE, C)).astype(np.float32)

    m = np.zeros_like(W)
    v = np.zeros_like(W)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            batch_indices = [all_indices[i] for i in idx]
            batch_y = y[idx]
            scores = np.zeros((len(idx), C), dtype=np.float32)
            for i, inds in enumerate(batch_indices):
                scores[i] = W[inds].sum(axis=0)
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(batch_y)), batch_y] -= 1.0
            probs /= len(batch_y)
            grad = np.zeros_like(W)
            for i, inds in enumerate(batch_indices):
                grad[inds] += probs[i:i+1]
            grad += L2 * W
            t += 1
            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * (grad * grad)
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x4E474C31
    out = struct.pack("<6i", magic, d, 0, C, FEATURE_SIZE, MAX_ORDER)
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

static uint32_t fnv1a(const unsigned char *data, int len) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x4E474C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], FEATURE_SIZE = hd[4], MAX_ORDER = hd[5];
    if (C < 1 || C > 256 || H != 0 || d != 16 || MAX_ORDER < 1 || MAX_ORDER > 4) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expected = 24 + (long)FEATURE_SIZE * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 6);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(scores, 0, C * sizeof(float));
        for (int order = 1; order <= MAX_ORDER; order++) {
            for (int start = 0; start <= d - order; start++) {
                uint32_t h = fnv1a(xi + start, order);
                int idx = h % FEATURE_SIZE;
                const float *w = W + (long)idx * C;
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