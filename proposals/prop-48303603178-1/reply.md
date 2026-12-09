```hypothesis
Family: label-hashngram — linear model on hashed n-gram features (lengths 1–4) from the 16-byte context.
Why: Character-level language modeling benefits from short n-grams; feature hashing compresses the huge n-gram space into a fixed bucket array, enabling a fast linear model that captures local statistics better than per-position one-hot (label-linear) and avoids the overhead of Kneser-Ney smoothing.
Failure signal: If dev accuracy ≤ 0.5157 (label-kn) or CPU cost per item exceeds label-linear by >2×, the approach does not meet the goal.
```

```python
"""label-hashngram: linear model on hashed n-grams (lengths 1-4) from 16-byte context.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x484E474C, d, B, C, max_ngram, hash_seed; float32 W[B][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid (tuned on last 20% of train.in)
GRID = {
    'B': [1024, 2048, 4096],
    'lr': [0.1, 0.03, 0.01],
    'l2': [1e-4, 1e-3],
    'max_ngram': [3, 4],
    'epochs': [5, 10],
}
FNV_OFFSET = 0x811C9DC5
FNV_PRIME = 0x01000193


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fnv1a_32(buf):
    h = FNV_OFFSET
    for b in buf:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFF
    return h


def extract_buckets(seq, B, max_ngram):
    """Return array of bucket indices for all n-grams in seq (length 16)."""
    buckets = []
    L = len(seq)
    for s in range(L):
        for l in range(1, max_ngram + 1):
            if s + l <= L:
                h = fnv1a_32(seq[s:s + l])
                buckets.append(h % B)
    return np.array(buckets, dtype=np.int32)


def make_features(X, B, max_ngram):
    """Dense feature matrix (n, B) with counts of hashed n-grams."""
    n = X.shape[0]
    F = np.zeros((n, B), dtype=np.float32)
    for i in range(n):
        buckets = extract_buckets(X[i], B, max_ngram)
        np.add.at(F[i], buckets, 1.0)
    return F


def softmax_logits(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    return exp / exp.sum(axis=1, keepdims=True)


def accuracy(logits, y):
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def train_linear(F, y, C, lr, l2, epochs, batch, rng):
    n, B = F.shape
    W = (rng.uniform(-1, 1, (B, C)) * math.sqrt(6.0 / B)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            f, yy = F[idx], y[idx]
            logits = f @ W + b
            probs = softmax_logits(logits)
            probs[np.arange(len(yy)), yy] -= 1.0
            probs /= len(yy)
            gW = f.T @ probs + l2 * W
            gb = probs.sum(axis=0)
            t += 1
            beta1, beta2 = 0.9, 0.999
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * gW * gW
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * gb * gb
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= lr * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    tune_size = n // 5
    tr_X, tu_X = X[:-tune_size], X[-tune_size:]
    tr_y, tu_y = y[:-tune_size], y[-tune_size:]

    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_W, best_b = -1, None, None, None

    for B in GRID['B']:
        tr_F = make_features(tr_X, B, GRID['max_ngram'][0])  # use first max_ngram for grid; we'll vary below
        tu_F = make_features(tu_X, B, GRID['max_ngram'][0])
        for max_ngram in GRID['max_ngram']:
            if max_ngram != GRID['max_ngram'][0]:
                tr_F = make_features(tr_X, B, max_ngram)
                tu_F = make_features(tu_X, B, max_ngram)
            for lr in GRID['lr']:
                for l2 in GRID['l2']:
                    for epochs in GRID['epochs']:
                        W, b = train_linear(tr_F, tr_y, C, lr, l2, epochs, 64, rng)
                        tu_logits = tu_F @ W + b
                        acc = accuracy(tu_logits, tu_y)
                        if acc > best_acc:
                            best_acc, best_params = acc, (B, max_ngram, lr, l2, epochs)
                            best_W, best_b = W.copy(), b.copy()
    print(f"Best tune acc: {best_acc:.4f} params: {best_params}", file=sys.stderr)

    # Retrain on full data with best params
    B, max_ngram, lr, l2, epochs = best_params
    full_F = make_features(X, B, max_ngram)
    W, b = train_linear(full_F, y, C, lr, l2, epochs, 64, rng)

    # Write weights
    magic = 0x484E474C  # "HNGL"
    hash_seed = FNV_OFFSET
    hdr = struct.pack("<6I", magic, X.shape[1], B, C, max_ngram, hash_seed)
    out = hdr + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-hashngram inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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

static uint32_t fnv1a_32(const unsigned char *buf, int len) {
    uint32_t h = 0x811C9DC5;
    for (int i = 0; i < len; i++) {
        h ^= buf[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x484E474C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], B = hd[2], C = hd[3], max_ngram = hd[4];
    uint32_t hash_seed = hd[5];
    if (d != 16 || C < 1 || C > 256 || max_ngram < 1 || max_ngram > 16) {
        fprintf(stderr, "bad header values\n"); return 3;
    }
    size_t expected = 24 + (size_t)B * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 6);
    const float *b = W + (size_t)B * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, b, sizeof(float) * C);
        for (int s = 0; s < d; s++) {
            for (int l = 1; l <= max_ngram; l++) {
                if (s + l > d) break;
                uint32_t h = fnv1a_32(xi + s, l);
                int bucket = h % B;
                const float *w = W + (size_t)bucket * C;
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