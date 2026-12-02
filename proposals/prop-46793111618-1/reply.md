```hypothesis
Family: label-ngramhash (linear model over hashed suffix n-grams of the 16-byte context).
Why: Character-level language modeling is dominated by local suffix patterns (1- to 4-grams). 
Hashing n-grams to a fixed table (8192 buckets) captures these interactions with O(1) lookup per n-gram, 
adding only ~2 MB weights and ~260 FLOPs/item over the linear baseline. The linear unigram baseline ignores 
order beyond fixed positions; hashed bigrams/trigrams recover it cheaply.
Failure signal: If dev accuracy ≤ 0.3375 (label-linear), hashing collisions or insufficient n-gram length 
lose more signal than they gain, or position-specific unigrams already capture most predictive power.
```
```python
import json, math, struct, sys

import numpy as np

HASH_SIZE = 8192
MAX_N = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fnv1a_hash_bytes(bytes_seq, mod):
    h = 2166136261
    for b in bytes_seq:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h % mod


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    rng = np.random.default_rng(SEED)

    W = (rng.uniform(-1, 1, (HASH_SIZE, C)) * math.sqrt(6.0 / HASH_SIZE)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    ngram_hashes = np.zeros((n, MAX_N), dtype=np.int32)
    for i in range(n):
        ctx = X[i]
        for L in range(1, MAX_N + 1):
            ngram_hashes[i, L - 1] = fnv1a_hash_bytes(ctx[d - L:d], HASH_SIZE)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            hashes = ngram_hashes[idx]
            yy = y[idx]
            B = len(yy)

            S = b.astype(np.float32)
            for L in range(MAX_N):
                S += W[hashes[:, L]]

            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(B), yy] -= 1.0
            G = (P / B).astype(np.float32)

            grad_W = np.zeros_like(W)
            for L in range(MAX_N):
                np.add.at(grad_W, hashes[:, L], G)
            grad_W += L2 * W
            grad_b = G.sum(axis=0) + L2 * b
            grads = [grad_W, grad_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x4E47484C, HASH_SIZE, MAX_N, C)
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
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static uint32_t fnv1a_hash(const unsigned char *data, int len, uint32_t mod) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h % mod;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4E47484C) { fprintf(stderr, "bad weights\n"); return 3; }
    int hash_size = hd[1], max_n = hd[2], C = hd[3];
    if (C < 1 || C > 256 || hash_size < 1 || max_n < 1 || max_n > 16) {
        fprintf(stderr, "bad weights params\n"); return 3;
    }
    long expected = 16 + 4L * ((long)hash_size * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)hash_size * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b[c];

        for (int L = 1; L <= max_n; L++) {
            const unsigned char *ngram = xi + 16 - L;
            uint32_t h = fnv1a_hash(ngram, L, hash_size);
            const float *w = W + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```