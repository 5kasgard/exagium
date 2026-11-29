```hypothesis
Family: label-hashbigram. Adds hashed bigram features (adjacent byte pairs) to a linear unigram model, capturing local n-gram statistics crucial for character-level language modeling. The number of hash buckets is tuned on the 20% tuning split. Inference remains fast: two table lookups per position. Expected to beat label-linear (0.3375) by modeling pairwise interactions. Failure would show hash collisions or insufficient capacity hurt more than they help.
```

```python
"""label-hashbigram: linear unigram + hashed bigram features for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x4842474D, int32 d, B, C; float32 unigram[d][256][C], bigram[B][C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
B_GRID = [1024, 2048, 4096, 8192]   # tuned on last 20% of train.in
TUNE_EPOCHS = 20                    # epochs for each grid search run


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def hash_bigram_np(b1, b2, pos, B):
    """Vectorized 64-bit hash for (byte1, byte2, position) -> bucket in [0, B)."""
    h = (b1.astype(np.uint64) * 257 + b2.astype(np.uint64)) * 16 + pos.astype(np.uint64)
    h = (h ^ (h >> 33)) * np.uint64(0xff51afd7ed558ccd)
    h = (h ^ (h >> 33)) * np.uint64(0xc4ceb9fe1a85ec53)
    h = h ^ (h >> 33)
    return (h % B).astype(np.int32)


def train_model(X, y, B, epochs, rng):
    n, d = X.shape
    C = 65
    W_uni = rng.normal(0, 0.01, size=(d, 256, C)).astype(np.float32)
    W_bi = rng.normal(0, 0.01, size=(B, C)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [W_uni, W_bi, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # forward
            scores = np.tile(bias, (bs, 1))
            for j in range(d):
                scores += W_uni[j, xb[:, j]]
            for j in range(d - 1):
                bucket = hash_bigram_np(xb[:, j], xb[:, j + 1], j, B)
                scores += W_bi[bucket]

            # softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            grad_scores = probs
            grad_scores[np.arange(bs), yb] -= 1.0
            grad_scores /= bs

            # backward
            grad_bias = grad_scores.sum(axis=0)
            grad_W_uni = np.zeros_like(W_uni)
            grad_W_bi = np.zeros_like(W_bi)
            for j in range(d):
                np.add.at(grad_W_uni[j], xb[:, j], grad_scores)
            for j in range(d - 1):
                bucket = hash_bigram_np(xb[:, j], xb[:, j + 1], j, B)
                np.add.at(grad_W_bi, bucket, grad_scores)

            grad_W_uni += L2 * W_uni
            grad_W_bi += L2 * W_bi
            grads = [grad_W_uni, grad_W_bi, grad_bias]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    return W_uni, W_bi, bias


def evaluate(X, y, W_uni, W_bi, bias, B):
    n, d = X.shape
    correct = 0
    for s in range(0, n, BATCH):
        xb, yb = X[s:s + BATCH], y[s:s + BATCH]
        bs = len(yb)
        scores = np.tile(bias, (bs, 1))
        for j in range(d):
            scores += W_uni[j, xb[:, j]]
        for j in range(d - 1):
            bucket = hash_bigram_np(xb[:, j], xb[:, j + 1], j, B)
            scores += W_bi[bucket]
        pred = scores.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    assert d == 16 and C == 65

    # split: last 20% for tuning (file order)
    n = len(X)
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    # grid search over B
    best_B, best_acc = B_GRID[0], -1.0
    for B in B_GRID:
        rng = np.random.default_rng(SEED)
        W_uni, W_bi, bias = train_model(X_tr, y_tr, B, TUNE_EPOCHS, rng)
        acc = evaluate(X_tune, y_tune, W_uni, W_bi, bias, B)
        print(f"B={B} tune_acc={acc:.4f}")
        if acc > best_acc:
            best_acc, best_B = acc, B

    print(f"Best B={best_B} (acc={best_acc:.4f}), retraining on full data...")
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng = np.random.default_rng(SEED)
    W_uni, W_bi, bias = train_model(X, y, best_B, epochs, rng)

    # write weights
    magic = 0x4842474D  # 'HBGM'
    out = struct.pack("<4i", magic, d, best_B, C)
    out += W_uni.astype("<f4").tobytes()
    out += W_bi.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-hashbigram inference: ./infer weights.bin in.rec N
 * Each input record = 16 bytes. Output = 1 byte class index.
 * Weights: magic 0x4842474D, int32 d, B, C; float32 unigram[d][256][C], bigram[B][C], bias[C]. */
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

static inline uint32_t hash_bigram(uint8_t b1, uint8_t b2, uint8_t pos, uint32_t B) {
    uint64_t h = (uint64_t)b1 * 257 + b2;
    h = h * 16 + pos;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return (uint32_t)(h % B);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4842474D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], B = hd[2], C = hd[3];
    if (d != 16 || C != 65 || B <= 0) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * C + (long)B * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *W_uni = (const float *)(hd + 4);
    const float *W_bi  = W_uni + (long)d * 256 * C;
    const float *bias  = W_bi + (long)B * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        for (int j = 0; j < d; j++) {
            const float *w = W_uni + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }
        for (int j = 0; j < d - 1; j++) {
            uint32_t bucket = hash_bigram(xi[j], xi[j + 1], j, B);
            const float *w = W_bi + (long)bucket * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```