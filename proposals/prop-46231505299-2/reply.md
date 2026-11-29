```hypothesis
Family: label-bigram-hash — a linear model with hashed bigram features.
Why: Character-level language modeling benefits from local n-gram statistics; adding hashed bigrams (15 per 16-byte context) to the unigram linear model captures position-invariant pairwise dependencies with only 256×65 extra parameters.
Failure mode: If bigram collisions in the 256-bin hash table destroy signal, or if the linear model cannot weight bigrams position-specifically, accuracy will not exceed label-linear.
```
```python
"""Linear model with hashed bigram features for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: int32 magic=0x52474942, d=16, K=256, C=65, W=65;
float32 unigram[d][256][W], bigram[K][W], bias[W]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K = 256  # bigram hash table size
MAGIC = 0x52474942  # 'BIGR' little-endian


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
    C = card["classes"]
    d = X.shape[1]          # 16
    n = X.shape[0]

    # --- build unigram one-hot (n, d*256) ---
    Z_uni = np.zeros((n, d * 256), dtype=np.float32)
    for j in range(d):
        cols = X[:, j] + j * 256
        Z_uni[np.arange(n), cols] = 1.0

    # --- build bigram hashed counts (n, K) ---
    Z_bi = np.zeros((n, K), dtype=np.float32)
    for j in range(d - 1):
        h = (X[:, j].astype(np.uint16) * 257 + X[:, j + 1]) % K
        Z_bi[np.arange(n), h] += 1.0

    Z = np.concatenate([Z_uni, Z_bi], axis=1).astype(np.float32)  # (n, 4096+256)
    k = Z.shape[1]

    rng = np.random.default_rng(SEED)
    W = rng.uniform(-1, 1, (k, C)).astype(np.float32) * math.sqrt(6.0 / k)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            t += 1
            for p, gr, (m, v) in zip(params, [grad_W, grad_b], state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # --- split weights back into tables ---
    W_uni = W[:d * 256].reshape(d, 256, C)   # (16, 256, 65)
    W_bi = W[d * 256:]                        # (256, 65)

    # --- write weights.bin ---
    out = struct.pack("<5i", MAGIC, d, K, C, C)  # magic, d, K, C, W (=C)
    out += W_uni.astype("<f4").tobytes()
    out += W_bi.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Hashed bigram linear model: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: int32 magic=0x52474942, d=16, K=256, C=65, W=65;
 * float32 unigram[d][256][W], bigram[K][W], bias[W]. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x52474942) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3], W = hd[4];
    if (d != 16 || K != 256 || C != 65 || W != 65) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * W + (long)K * W + W);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *uni = (const float *)(hd + 5);
    const float *bi = uni + (long)d * 256 * W;
    const float *bias = bi + (long)K * W;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(acc, bias, W * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *row = uni + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += row[w];
        }
        for (int j = 0; j < d - 1; j++) {
            unsigned int h = (xi[j] * 257u + xi[j + 1]) % (unsigned int)K;
            const float *row = bi + (long)h * W;
            for (int w = 0; w < W; w++) acc[w] += row[w];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```