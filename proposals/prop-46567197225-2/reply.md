```hypothesis
The label-hash family uses feature hashing to combine unigram and bigram features into a fixed-size vector (D=4096), then trains a linear model with Adam. This captures local character dependencies (bigrams) without increasing memory, and should outperform label-linear (which only uses unigrams) on this character-level language modeling task. If it does not beat label-linear on dev accuracy, the approach fails.
```

```python
"""Hashing trick (unigrams + bigrams) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Features: for each of 16 positions hash (pos, byte); for each of 15 adjacent pairs hash (pos, byte1, byte2).
All hashed into D=4096 bins. Linear model with Adam (lr=3e-3, L2=1e-4, batch=64, epochs~25).
Weights format: magic 0x48415348, D, C; float32 W[D][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
D = 4096               # feature dimension (fixed)
HASH_MULT = 1234567    # simple multiplicative hash multiplier


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feature_indices(seq, D):
    """Return list of D-bin indices for unigrams and bigrams of seq (len 16)."""
    idxs = []
    # unigrams
    for pos, byte in enumerate(seq):
        key = (pos << 8) | byte
        idxs.append((key * HASH_MULT) % D)
    # bigrams
    for pos in range(len(seq) - 1):
        b1, b2 = seq[pos], seq[pos + 1]
        key = (pos << 16) | (b1 << 8) | b2
        idxs.append((key * HASH_MULT) % D)
    return idxs


def make_feature_matrix(indices_list, D):
    """Convert list of index lists to dense matrix (n, D) float32."""
    n = len(indices_list)
    mat = np.zeros((n, D), dtype=np.float32)
    for i, idxs in enumerate(indices_list):
        for idx in idxs:
            mat[i, idx] += 1.0
    return mat


def train_model(Z, y, C, epochs, batch_size, lr, l2, rng):
    n, d = Z.shape
    W = np.zeros((d, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            z, yy = Z[idx], y[idx]
            # forward
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)          # (batch, C)
            # gradients
            gW = z.T @ grad + l2 * W        # (d, C)
            gb = grad.sum(axis=0) + l2 * b  # (C,)
            # Adam update
            t += 1
            for param, grad, m, v in [(W, gW, mW, vW), (b, gb, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def evaluate(Z, y, W, b):
    logits = Z @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    C = card["classes"]
    # convert to numpy arrays
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    n = len(X)
    # tuning split: last 20%
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    # precompute feature indices for all examples
    all_indices = [feature_indices(X[i], D) for i in range(n)]
    # build dense matrices for train and tune
    Z_train = make_feature_matrix([all_indices[i] for i in train_idx], D)
    Z_tune = make_feature_matrix([all_indices[i] for i in tune_idx], D)
    y_train, y_tune = y[train_idx], y[tune_idx]
    rng = np.random.default_rng(SEED)
    # determine epochs from SAMPLES
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))
    # train on train split
    W, b = train_model(Z_train, y_train, C, epochs, BATCH, LR, L2, rng)
    # evaluate on tune split (for possible hyperparameter selection; here fixed)
    acc = evaluate(Z_tune, y_tune, W, b)
    print(f"tune accuracy: {acc:.4f}", file=sys.stderr)
    # retrain on full data
    Z_full = make_feature_matrix(all_indices, D)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W, b = train_model(Z_full, y, C, epochs_full, BATCH, LR, L2, rng)
    # write weights
    magic = 0x48415348  # "HASH"
    out = struct.pack("<3i", magic, D, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Hashing trick (unigrams + bigrams) linear model for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index).
 * Weights format: magic 0x48415348, int32 D, int32 C; float32 W[D][C], b[C]. */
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

#define HASH_MULT 1234567

static inline uint32_t hash_unigram(int pos, unsigned char byte, uint32_t D) {
    uint32_t key = ((uint32_t)pos << 8) | byte;
    return (key * HASH_MULT) % D;
}
static inline uint32_t hash_bigram(int pos, unsigned char b1, unsigned char b2, uint32_t D) {
    uint32_t key = ((uint32_t)pos << 16) | ((uint32_t)b1 << 8) | b2;
    return (key * HASH_MULT) % D;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x48415348) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], C = hd[2];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 12L + (long)D * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 3);
    const float *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memcpy(scores, b, C * sizeof(float));
        // unigrams
        for (int p = 0; p < 16; p++) {
            uint32_t idx = hash_unigram(p, xi[p], D);
            const float *row = W + (long)idx * C;
            for (int c = 0; c < C; c++) scores[c] += row[c];
        }
        // bigrams
        for (int p = 0; p < 15; p++) {
            uint32_t idx = hash_bigram(p, xi[p], xi[p+1], D);
            const float *row = W + (long)idx * C;
            for (int c = 0; c < C; c++) scores[c] += row[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```