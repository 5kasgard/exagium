```hypothesis
We propose "label-hashed-ngram": a linear model with feature-hashed n-gram features (unigrams, bigrams, trigrams) over the 16-byte context. Feature hashing compresses the large n-gram space into a fixed-size weight matrix, enabling fast training and inference. This captures local dependencies better than Kneser-Ney while being much faster than neural models. If dev accuracy does not exceed 0.5157, the hypothesis fails.
```

```python
import json, struct, sys
import numpy as np

# Constants
HASH_SIZE = 1 << 18  # 262144
MAX_ORDER = 3
SEED = 1
LR = 0.3
L2 = 1e-4
BATCH = 64
EPOCHS = 10
TUNING_FRAC = 0.2

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def hash32(feature_tuple):
    h = 0x9e3779b9
    for x in feature_tuple:
        h ^= x + 0x9e3779b9 + ((h << 6) & 0xffffffff) + (h >> 2)
    return h & 0xffffffff

def compute_feature_indices(context_bytes, hash_size):
    """context_bytes: bytes of length 16. Returns list of feature indices."""
    indices = []
    L = len(context_bytes)
    # unigrams
    for pos in range(L):
        b = context_bytes[pos]
        idx = hash32((0, pos, b)) & (hash_size - 1)
        indices.append(idx)
    # bigrams
    for pos in range(L-1):
        b1 = context_bytes[pos]
        b2 = context_bytes[pos+1]
        idx = hash32((1, pos, b1, b2)) & (hash_size - 1)
        indices.append(idx)
    # trigrams
    for pos in range(L-2):
        b1 = context_bytes[pos]
        b2 = context_bytes[pos+1]
        b3 = context_bytes[pos+2]
        idx = hash32((2, pos, b1, b2, b3)) & (hash_size - 1)
        indices.append(idx)
    # bias feature (last row)
    indices.append(hash_size)
    return indices

def softmax_and_loss(scores, target):
    max_s = np.max(scores)
    exp_s = np.exp(scores - max_s)
    probs = exp_s / np.sum(exp_s)
    loss = -np.log(probs[target] + 1e-12)
    grad = probs.copy()
    grad[target] -= 1.0
    return loss, grad

def train_epoch(X, y, W, lr, l2, batch_size, rng):
    n = X.shape[0]
    order = rng.permutation(n)
    total_loss = 0.0
    C = W.shape[1]
    hash_size = W.shape[0] - 1
    for start in range(0, n, batch_size):
        idx = order[start:start+batch_size]
        batch_size_actual = len(idx)
        grad = np.zeros_like(W)
        batch_loss = 0.0
        for i in idx:
            context = X[i]
            target = y[i]
            feat_indices = compute_feature_indices(context, hash_size)
            scores = W[feat_indices].sum(axis=0)
            loss, dscores = softmax_and_loss(scores, target)
            batch_loss += loss
            for f_idx in feat_indices:
                grad[f_idx] += dscores
        total_loss += batch_loss
        W -= lr * (grad / batch_size_actual)
        if l2 > 0:
            W[:-1] *= (1.0 - lr * l2)
    return total_loss / n

def evaluate(X, y, W):
    n = X.shape[0]
    hash_size = W.shape[0] - 1
    correct = 0
    for i in range(n):
        context = X[i]
        target = y[i]
        feat_indices = compute_feature_indices(context, hash_size)
        scores = W[feat_indices].sum(axis=0)
        pred = np.argmax(scores)
        if pred == target:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    X = np.frombuffer(b"".join(train_in), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in train_key], dtype=np.int64)
    n = X.shape[0]
    assert y.shape[0] == n

    # Split tuning set (last 20%)
    tune_size = int(n * TUNING_FRAC)
    train_size = n - tune_size
    X_train, X_tune = X[:train_size], X[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]

    rng = np.random.default_rng(SEED)

    # Hyperparameter tuning on tuning split
    best_lr = LR
    best_acc = 0.0
    for lr_candidate in [0.1, 0.3, 1.0]:
        W = np.zeros((HASH_SIZE + 1, C), dtype=np.float32)
        for epoch in range(3):
            train_epoch(X_train, y_train, W, lr_candidate, L2, BATCH, rng)
        acc = evaluate(X_tune, y_tune, W)
        if acc > best_acc:
            best_acc = acc
            best_lr = lr_candidate

    # Retrain on all data with best_lr
    W = np.zeros((HASH_SIZE + 1, C), dtype=np.float32)
    for epoch in range(EPOCHS):
        train_epoch(X, y, W, best_lr, L2, BATCH, rng)

    # Write weights
    magic = 0x484E4731  # 'HNG1'
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<iiiii", magic, HASH_SIZE, C, d, MAX_ORDER))
        f.write(W.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

static uint32_t hash32(const uint32_t *data, int len) {
    uint32_t h = 0x9e3779b9;
    for (int i = 0; i < len; i++) {
        uint32_t x = data[i];
        h ^= x + 0x9e3779b9 + ((h << 6) & 0xffffffff) + (h >> 2);
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x484E4731) { fprintf(stderr, "bad weights\n"); return 3; }
    int hash_size = hd[1];
    int C = hd[2];
    int d = hd[3];
    int max_order = hd[4];
    if (C < 1 || C > 256 || d != 16 || max_order != 3) {
        fprintf(stderr, "bad weights params\n"); return 3;
    }
    long expected = 20 + 4L * (hash_size + 1) * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *W = (float *)(hd + 5);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *scores = malloc(C * sizeof(float));
    uint32_t feature_data[5];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        const float *bias_row = W + (long)hash_size * C;
        memcpy(scores, bias_row, C * sizeof(float));
        for (int p = 0; p < d; p++) {
            feature_data[0] = 0; feature_data[1] = p; feature_data[2] = xi[p];
            uint32_t idx = hash32(feature_data, 3) & (hash_size - 1);
            const float *row = W + (long)idx * C;
            for (int c = 0; c < C; c++) scores[c] += row[c];
        }
        for (int p = 0; p < d - 1; p++) {
            feature_data[0] = 1; feature_data[1] = p; feature_data[2] = xi[p]; feature_data[3] = xi[p+1];
            uint32_t idx = hash32(feature_data, 4) & (hash_size - 1);
            const float *row = W + (long)idx * C;
            for (int c = 0; c < C; c++) scores[c] += row[c];
        }
        for (int p = 0; p < d - 2; p++) {
            feature_data[0] = 2; feature_data[1] = p; feature_data[2] = xi[p]; feature_data[3] = xi[p+1]; feature_data[4] = xi[p+2];
            uint32_t idx = hash32(feature_data, 5) & (hash_size - 1);
            const float *row = W + (long)idx * C;
            for (int c = 0; c < C; c++) scores[c] += row[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(scores);
    return 0;
}
```