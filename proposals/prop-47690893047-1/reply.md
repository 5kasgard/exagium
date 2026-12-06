```hypothesis
Family: label-hashngram — a linear model on hashed character n-grams (1..4) from the 16-byte context.
Why: Kneser-Ney captures n-gram statistics but with a fixed vocabulary; hashing lets us use a large, fixed-size
  parameter vector (buckets × 65) that fits in cache and avoids pointer chasing. The 16-byte context yields
  58 n-grams (1- to 4-grams); summing their bucket weights is a fast, memory-efficient way to model
  sub-word structure. A small bucket count (2048) keeps inference under 2k instructions/item.
Failure signal: dev accuracy ≤ 0.50 (below label-kn’s 0.5157) or Ir/item > 5000.
```

```python
"""label-hashngram: linear model on hashed character n-grams (1..4).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x484E474C, int32 buckets, C, nmin, nmax; float32 W[buckets*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BUCKETS_CHOICES = [1024, 2048, 4096]
NMIN, NMAX = 1, 4
LR, L2, BATCH, EPOCHS_TUNE, EPOCHS_FULL = 0.1, 1e-5, 256, 5, 15


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fnv1a_32(buf: bytes) -> int:
    h = 0x811c9dc5
    for b in buf:
        h ^= b
        h = (h * 0x01000193) & 0xffffffff
    return h


def ngram_hashes(seq: np.ndarray, buckets: int) -> np.ndarray:
    """Return array of bucket indices for all n-grams (1..4) in the 16-byte sequence."""
    hashes = []
    for n in range(NMIN, NMAX + 1):
        for i in range(0, 17 - n):
            h = fnv1a_32(seq[i:i + n].tobytes())
            hashes.append(h % buckets)
    return np.array(hashes, dtype=np.int32)


def softmax_grad(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def train_one_split(X: np.ndarray, y: np.ndarray, buckets: int, epochs: int, rng: np.random.Generator):
    C = 65
    W = rng.normal(0, 0.01, (buckets, C)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    n = len(X)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # accumulate bucket weights
            logits = np.zeros((len(xb), C), np.float32)
            for i, xi in enumerate(xb):
                h = ngram_hashes(xi, buckets)
                logits[i] = W[h].sum(axis=0)
            logits += b
            g = softmax_grad(logits, yb).astype(np.float32)   # (B, C)
            # gradient for W: for each example, add g[i] to each of its buckets
            grad_W = np.zeros_like(W)
            for i, xi in enumerate(xb):
                h = ngram_hashes(xi, buckets)
                grad_W[h] += g[i]
            grad_W += L2 * W
            grad_b = g.sum(axis=0) + L2 * b
            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            mW = beta1 * mW + (1 - beta1) * grad_W
            vW = beta2 * vW + (1 - beta2) * grad_W * grad_W
            mb = beta1 * mb + (1 - beta1) * grad_b
            vb = beta2 * vb + (1 - beta2) * grad_b * grad_b
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    return W, b


def evaluate(X: np.ndarray, y: np.ndarray, W: np.ndarray, b: np.ndarray, buckets: int) -> float:
    correct = 0
    for xi, yi in zip(X, y):
        h = ngram_hashes(xi, buckets)
        scores = W[h].sum(axis=0) + b
        if scores.argmax() == yi:
            correct += 1
    return correct / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 65

    rng = np.random.default_rng(SEED)
    n = len(X)
    tune_sz = n // 5
    X_train, X_tune = X[:-tune_sz], X[-tune_sz:]
    y_train, y_tune = y[:-tune_sz], y[-tune_sz:]

    # hyperparameter search on tuning split
    best_acc, best_buckets = -1, BUCKETS_CHOICES[0]
    for buckets in BUCKETS_CHOICES:
        W, b = train_one_split(X_train, y_train, buckets, EPOCHS_TUNE, rng)
        acc = evaluate(X_tune, y_tune, W, b, buckets)
        if acc > best_acc:
            best_acc, best_buckets = acc, buckets

    # retrain on all data
    W, b = train_one_split(X, y, best_buckets, EPOCHS_FULL, rng)

    # write weights
    magic = 0x484E474C  # "LGHN"
    out = struct.pack("<5i", magic, best_buckets, C, NMIN, NMAX)
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-hashngram infer: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x484E474C, int32 buckets, C, nmin, nmax; float W[buckets*C], b[C]. */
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

/* FNV-1a 32-bit, identical to Python implementation */
static uint32_t fnv1a_32(const unsigned char *buf, int len) {
    uint32_t h = 0x811c9dc5u;
    for (int i = 0; i < len; i++) {
        h ^= buf[i];
        h *= 0x01000193u;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x484E474C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int buckets = hd[1], C = hd[2], nmin = hd[3], nmax = hd[4];
    if (buckets <= 0 || C != 65 || nmin != 1 || nmax != 4) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 20L + 4L * ((long)buckets * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 5);
    const float *b = W + (long)buckets * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b[c];

        /* n-grams of length 1..4 */
        for (int n = 1; n <= 4; n++) {
            for (int start = 0; start <= 16 - n; start++) {
                uint32_t h = fnv1a_32(xi + start, n) % (uint32_t)buckets;
                const float *w = W + (long)h * C;
                for (int c = 0; c < C; c++) scores[c] += w[c];
            }
        }

        best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```