```hypothesis
The label-hashngram family augments the linear unigram model with bigram and trigram features via feature hashing (FNV-1a, 8192 buckets). This captures local character transitions essential for next-character prediction in tinyshakespeare, while the fixed hash table keeps parameters (8192×65) and inference cost low (~3× label-linear). It should beat label-linear's 0.3375 dev accuracy. Failure: dev accuracy ≤ 0.3375 or instruction count > 2× label-linear.
```
```python
import json, math, struct, sys

import numpy as np

M = 8192          # hash table size
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
FNV_OFFSET = 2166136261
FNV_PRIME = 16777619
MASK32 = 0xFFFFFFFF


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fnv1a_ngram(ngram_type, pos, bytes_arr):
    h = FNV_OFFSET
    h ^= ngram_type; h = (h * FNV_PRIME) & MASK32
    h ^= pos; h = (h * FNV_PRIME) & MASK32
    for b in bytes_arr:
        h ^= b; h = (h * FNV_PRIME) & MASK32
    return h % M


def compute_indices(x):
    inds = []
    for j in range(16):
        inds.append(fnv1a_ngram(1, j, [x[j]]))
    for j in range(15):
        inds.append(fnv1a_ngram(2, j, [x[j], x[j + 1]]))
    for j in range(13):
        inds.append(fnv1a_ngram(3, j, [x[j], x[j + 1], x[j + 2]]))
    return inds


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Precompute feature indices for all examples
    indices = np.zeros((n, 45), dtype=np.int32)
    for i in range(n):
        indices[i] = compute_indices(X[i])

    # Initialize weights
    W = rng.normal(0, 0.01, (M, C)).astype(np.float32)
    b = np.zeros(C, np.float32)

    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_idx = indices[idx]          # (B, 45)
            batch_y = y[idx]                  # (B,)
            B = len(batch_y)

            # Forward
            scores = W[batch_idx].sum(axis=1) + b   # (B, C)
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            # Gradient
            dscores = probs
            dscores[np.arange(B), batch_y] -= 1.0
            dscores /= B

            db = dscores.sum(axis=0)
            dW = np.zeros_like(W)
            np.add.at(dW, batch_idx.ravel(), np.repeat(dscores, 45, axis=0))
            dW += L2 * W

            t += 1
            for param, grad, m, v in ((W, dW, m_W, v_W), (b, db, m_b, v_b)):
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights: magic HNG1 (0x484E4731), d=16, M, C, then W (M*C float32), b (C float32)
    out = struct.pack("<4i", 0x484E4731, 16, M, C)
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

static uint32_t fnv1a_ngram(int type, int pos, const unsigned char *bytes, int len, uint32_t M) {
    uint32_t h = 2166136261u;
    h ^= (uint32_t)type; h *= 16777619u;
    h ^= (uint32_t)pos; h *= 16777619u;
    for (int i = 0; i < len; i++) {
        h ^= bytes[i]; h *= 16777619u;
    }
    return h % M;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x484E4731) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], M = hd[2], C = hd[3];
    if (d != 16 || C < 1 || C > 256 || nw != 16 + 4L * ((long)M * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)M * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    uint32_t idx[45];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int p = 0;
        for (int j = 0; j < 16; j++) idx[p++] = fnv1a_ngram(1, j, xi + j, 1, M);
        for (int j = 0; j < 15; j++) idx[p++] = fnv1a_ngram(2, j, xi + j, 2, M);
        for (int j = 0; j < 14; j++) idx[p++] = fnv1a_ngram(3, j, xi + j, 3, M);

        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int f = 0; f < 45; f++) {
            const float *w = W + (long)idx[f] * C;
            for (int c = 0; c < C; c++) acc[c] += w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```