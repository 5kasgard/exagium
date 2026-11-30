```hypothesis
Family: label-onehot. Encodes each ordinal pixel (0..16) as a one-hot vector and trains a linear model (logistic regression) with Adam. This captures non-linear per-pixel effects without hidden layers, so it should exceed label-linear's 0.9613 dev accuracy while staying fast (≈640 multiply-adds/item). If dev accuracy ≤ 0.9613, the hypothesis fails.
```

```python
"""label-onehot: one-hot encoding of ordinal features + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR_GRID = [0.03, 0.1, 0.3]
L2_GRID = [1e-4, 1e-3, 1e-2]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
TUNE_EPOCHS = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encodings(X, types):
    """Return list of (min_j, K_j, E_j) where E_j is (256, K_j) one-hot lookup."""
    enc = []
    for j, t in enumerate(types):
        col = X[:, j]
        if t == "ordinal":
            mn, mx = col.min(), col.max()
            K = mx - mn + 1
            E = np.zeros((256, K), np.float32)
            for v in range(mn, mx + 1):
                E[v, v - mn] = 1.0
            enc.append((mn, K, E))
        else:  # categorical (not used here but kept for generality)
            vals = np.unique(col)
            K = len(vals)
            E = np.zeros((256, K), np.float32)
            for idx, v in enumerate(vals):
                E[v, idx] = 1.0
            enc.append((0, K, E))  # min=0 for categorical
    return enc

def make_Z(X, enc):
    """Concatenate one-hot vectors for each feature."""
    parts = [E[X[:, j]] for j, (_, _, E) in enumerate(enc)]
    return np.concatenate(parts, axis=1).astype(np.float32)

def train_logreg(Z, y, C, lr, l2, epochs, rng):
    n, k = Z.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + l2 * W
            gb = grad.sum(0)
            t += 1
            # Adam
            for param, grad, m, v in [(W, gW, mW, vW), (b, gb, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b

def accuracy(Z, y, W, b):
    scores = Z @ W + b
    preds = scores.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    enc = build_encodings(X, types)
    Z = make_Z(X, enc)
    n = X.shape[0]
    tune_start = int(0.8 * n)
    train_idx = np.arange(tune_start)
    tune_idx = np.arange(tune_start, n)

    # Hyperparameter tuning on the tuning split
    best_acc, best_lr, best_l2 = -1, LR_GRID[0], L2_GRID[0]
    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_logreg(Z[train_idx], y[train_idx], C, lr, l2, TUNE_EPOCHS, rng)
            acc = accuracy(Z[tune_idx], y[tune_idx], W, b)
            if acc > best_acc:
                best_acc, best_lr, best_l2 = acc, lr, l2

    # Final training on all data
    W, b = train_logreg(Z, y, C, best_lr, best_l2, MAX_EPOCHS, rng)

    # Pack weights: magic, d, C, min_j[d], K_j[d], then W matrices, then bias
    d = X.shape[1]
    magic = 0x4F4E4548  # "ONEH"
    min_arr = np.array([mn for mn, _, _ in enc], dtype=np.int32)
    K_arr = np.array([K for _, K, _ in enc], dtype=np.uint32)
    # W is (total_K, C) where total_K = sum(K_j). We need to write per-feature blocks.
    # We have W as a single big matrix because Z was concatenated. We must split it back.
    # Reconstruct the same concatenation order to know slices.
    offsets = []
    off = 0
    for _, K, _ in enc:
        offsets.append((off, off + K))
        off += K
    # Write
    out = bytearray()
    out += struct.pack("<3i", magic, d, C)
    out += min_arr.tobytes()
    out += K_arr.tobytes()
    for (start, end) in offsets:
        out += W[start:end].astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-onehot inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (ordinal 0..16). Output: one byte class index. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4F4E4548) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    int32_t *min_j = hd + 3;
    uint32_t *K_j = (uint32_t *)(min_j + d);
    float *W = (float *)(K_j + d);
    /* compute total_K and check size */
    long total_K = 0;
    for (int j = 0; j < d; j++) total_K += K_j[j];
    long expected = 12 + 8L * d + 4L * (total_K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    /* pointers to each feature's weight matrix */
    float **W_j = malloc(d * sizeof(float *));
    float *cur = W;
    for (int j = 0; j < d; j++) {
        W_j[j] = cur;
        cur += (long)K_j[j] * C;
    }
    float *bias = cur;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = bias[c];
        for (int j = 0; j < d; j++) {
            int idx = xi[j] - min_j[j];
            if (idx >= 0 && (uint32_t)idx < K_j[j]) {
                const float *row = W_j[j] + (long)idx * C;
                for (int c = 0; c < C; c++) acc[c] += row[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```