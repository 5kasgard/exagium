```hypothesis
A discriminative n-gram model with feature hashing (maxent) shares parameters across all n-grams (1..5) via a fixed-size hash table, avoiding Kneser-Ney's sparsity issues while capturing longer contexts. It should exceed label-kn's 0.5157 dev accuracy. Failure: dev accuracy ≤ 0.5157 or CPU cost ≥ label-kn.
```

```python
import json, math, struct, sys
import numpy as np

TABLE_SIZE = 65536
MAX_NGRAM = 5
LR, MOMENTUM, L2, BATCH, EPOCHS = 0.1, 0.9, 1e-4, 64, 20
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash_ngram(ngram, table_size):
    h = len(ngram)
    for b in ngram:
        h = (h * 31 + b) & 0xFFFFFFFF
    return h % table_size

def compute_features(X, max_ngram, table_size):
    """X: (batch, 16) uint8 -> (batch, n_features) int32"""
    ngram_pos = []
    for L in range(1, max_ngram + 1):
        for start in range(0, 17 - L):
            ngram_pos.append((start, L))
    n_feat = len(ngram_pos)
    batch = X.shape[0]
    feats = np.empty((batch, n_feat), dtype=np.int32)
    for b in range(batch):
        for idx, (start, L) in enumerate(ngram_pos):
            ngram = X[b, start:start + L]
            feats[b, idx] = hash_ngram(ngram, table_size)
    return feats

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x, dtype=np.float32)
    return e / e.sum(axis=1, keepdims=True)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    W = rng.uniform(-0.01, 0.01, (TABLE_SIZE, C)).astype(np.float32)
    V = np.zeros_like(W)

    n_feat = sum(17 - L for L in range(1, MAX_NGRAM + 1))
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            feats = compute_features(Xb, MAX_NGRAM, TABLE_SIZE)  # (B, n_feat)
            B = len(yb)
            # gather weights
            Wb = W[feats]  # (B, n_feat, C)
            scores = Wb.sum(axis=1)  # (B, C)
            probs = softmax(scores)
            grad_scores = probs
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B
            # accumulate gradient per feature
            grad_W = np.zeros_like(W)
            flat_idx = feats.ravel()
            flat_grad = np.repeat(grad_scores, n_feat, axis=0)
            np.add.at(grad_W, flat_idx, flat_grad)
            grad_W += 2 * L2 * W
            V = MOMENTUM * V - LR * grad_W
            W += V

    # write weights
    magic = 0x4D454E47  # 'MENG'
    out = struct.pack("<4i", magic, TABLE_SIZE, C, MAX_NGRAM)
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

static uint32_t hash_ngram(const unsigned char *ngram, int len, uint32_t table_size) {
    uint32_t h = len;
    for (int i = 0; i < len; i++) h = h * 31 + ngram[i];
    return h % table_size;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4D454E47) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t table_size = hd[1], C = hd[2], max_ngram = hd[3];
    if (C != 65 || max_ngram > 5 || table_size != 65536) { fprintf(stderr, "bad weights config\n"); return 3; }
    size_t expected = 16 + (size_t)table_size * C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    int d = 16;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(scores, 0, C * sizeof(float));
        for (int L = 1; L <= max_ngram; L++) {
            for (int start = 0; start <= d - L; start++) {
                uint32_t idx = hash_ngram(xi + start, L, table_size);
                const float *w = W + (size_t)idx * C;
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