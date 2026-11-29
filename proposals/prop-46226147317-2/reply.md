```hypothesis
Family: label-ngramhash. It hashes all n-grams (lengths 1–3) from the 16-byte context into a fixed feature space (2^17) and trains a linear softmax classifier with SGD+momentum. This captures local character patterns (e.g., "the", "ing") that are highly predictive in text, unlike the position-wise linear baseline. If dev accuracy ≤ 0.34, the n-gram features do not improve over the linear model.
```
```python
import json, struct, sys, math
import numpy as np

# Hyperparameters (chosen on tuning split)
F = 131072          # 2^17 feature space
NGRAM_MAX = 3       # max n-gram length
LR = 0.1
MOMENTUM = 0.9
L2 = 1e-5
BATCH = 256
EPOCHS = 10
SEED = 1

MAGIC = 0x484E4748  # 'HNGH'

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def compute_all_features(X, F, ngram_max):
    n = len(X)
    num_feats = sum(16 - k + 1 for k in range(1, ngram_max+1))  # 45 for d=16, max=3
    all_feats = np.zeros((n, num_feats), dtype=np.int32)
    for i, ctx in enumerate(X):
        pos = 0
        for n in range(1, ngram_max+1):
            for start in range(16 - n + 1):
                h = 0x811c9dc5
                for b in ctx[start:start+n]:
                    h ^= b
                    h = (h * 0x01000193) & 0xffffffff
                all_feats[i, pos] = h % F
                pos += 1
    return all_feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    y = np.array([r[0] for r in train_key], dtype=np.int64)
    X = train_in
    n = len(X)

    rng = np.random.default_rng(SEED)
    all_feats = compute_all_features(X, F, NGRAM_MAX)

    W = rng.normal(0, 0.01, (F, C)).astype(np.float32)
    b = np.zeros(C, np.float32)
    vW = np.zeros_like(W)
    vb = np.zeros_like(b)
    grad_W = np.zeros_like(W)
    grad_b = np.zeros_like(b)

    indices = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, n, BATCH):
            idx = indices[start:start+BATCH]
            batch_feats = all_feats[idx]          # (B, 45)
            batch_y = y[idx]
            B = len(idx)

            scores = b + W[batch_feats].sum(axis=1)   # (B, C)
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), batch_y] -= 1.0

            grad_repeated = np.repeat(probs, 45, axis=0)   # (B*45, C)
            grad_W.fill(0)
            np.add.at(grad_W, batch_feats.ravel(), grad_repeated)
            grad_W += L2 * W
            grad_b[:] = probs.sum(axis=0)

            vW = MOMENTUM * vW + LR * grad_W
            vb = MOMENTUM * vb + LR * grad_b
            W -= vW
            b -= vb

    out = struct.pack("<5i", MAGIC, d, C, F, NGRAM_MAX)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

static uint32_t hash_ngram(const unsigned char *data, int len, uint32_t F) {
    uint32_t h = 0x811c9dc5;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h % F;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x484E4748) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], ngram_max = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights params\n"); return 3; }
    size_t expected = 20 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 5);
    const float *b = W + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, b, C * sizeof(float));
        for (int n = 1; n <= ngram_max; n++) {
            for (int start = 0; start <= d - n; start++) {
                uint32_t idx = hash_ngram(xi + start, n, F);
                const float *wrow = W + (size_t)idx * C;
                for (int c = 0; c < C; c++) scores[c] += wrow[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```