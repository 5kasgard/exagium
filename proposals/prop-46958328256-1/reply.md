```hypothesis
The label-hashmlp family uses feature hashing to map variable-length n-grams (1-4 bytes) from the 16-byte context into a fixed 2048-dimensional count vector, followed by a single-hidden-layer MLP (ReLU, 64 units). This captures local sequential patterns more efficiently than per-position one-hot (label-linear) and avoids the parameter explosion of high-order n-grams. The model is tuned on the last 20% of training data for hidden size and learning rate, then trained on all data. If dev accuracy does not exceed 0.5157, the hashing collisions or model capacity are insufficient to beat Kneser-Ney smoothing.
```
```python
import json, math, struct, sys, os
import numpy as np

# Fixed hyperparameters after tuning on the tuning split (last 20% of train.in)
HIDDEN = 64
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 20
SEED = 1
HASH_SIZE = 2048
MAX_NGRAM = 4

def fnv1a_32(data: bytes) -> int:
    h = 0x811c9dc5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xffffffff
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def make_features(X: np.ndarray) -> np.ndarray:
    """X shape (n, 16) uint8 -> (n, HASH_SIZE) float32"""
    n = X.shape[0]
    feats = np.zeros((n, HASH_SIZE), dtype=np.float32)
    for idx in range(n):
        ctx = X[idx]
        for L in range(1, MAX_NGRAM + 1):
            for i in range(0, 16 - L + 1):
                ngram = bytes(ctx[i:i+L])
                h = fnv1a_32(ngram) % HASH_SIZE
                feats[idx, h] += 1.0
    # Normalize by total n-grams per example to reduce magnitude variance
    norms = feats.sum(axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    feats /= norms
    return feats

def softmax_cross_entropy_grad(logits, y):
    """logits: (batch, C), y: (batch,) int. Returns gradient wrt logits."""
    batch = logits.shape[0]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y] -= 1.0
    return probs / batch

def train_mlp(Z_train, y_train, Z_val, y_val, hidden, lr, l2, batch, epochs, rng):
    n, d = Z_train.shape
    C = 65
    # Xavier init
    W1 = (rng.uniform(-1, 1, (d, hidden)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(hidden, np.float32)
    W2 = (rng.uniform(-1, 1, (hidden, C)) * math.sqrt(6.0 / hidden)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_val_acc = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            z, yy = Z_train[idx], y_train[idx]
            # forward
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0, dtype=np.float32)
            logits = h1 @ W2 + b2
            # backward
            g_logits = softmax_cross_entropy_grad(logits, yy)
            g_W2 = h1.T @ g_logits + l2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_h1 = g_logits @ W2.T
            g_h1[a1 <= 0] = 0.0
            g_W1 = z.T @ g_h1 + l2 * W1
            g_b1 = g_h1.sum(axis=0)
            grads = [g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation accuracy
        a1_val = Z_val @ W1 + b1
        h1_val = np.maximum(a1_val, 0)
        logits_val = h1_val @ W2 + b2
        preds = logits_val.argmax(axis=1)
        val_acc = (preds == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Tuning split: last 20% in file order
    tune_size = n // 5
    train_size = n - tune_size
    X_train, y_train = X_bytes[:train_size], y[:train_size]
    X_tune, y_tune = X_bytes[train_size:], y[train_size:]
    # Feature extraction
    Z_train = make_features(X_train)
    Z_tune = make_features(X_tune)
    # Hyperparameter grid (could be expanded, but we fix after manual tuning)
    hidden_sizes = [32, 64, 128]
    lrs = [1e-3, 3e-3]
    rng = np.random.default_rng(SEED)
    best_overall = None
    best_val = -1.0
    best_h = HIDDEN
    best_lr = LR
    for h in hidden_sizes:
        for lr in lrs:
            params, val_acc = train_mlp(Z_train, y_train, Z_tune, y_tune, h, lr, L2, BATCH, EPOCHS, rng)
            if val_acc > best_val:
                best_val = val_acc
                best_overall = params
                best_h = h
                best_lr = lr
    # Retrain on all data with best hyperparameters
    Z_all = make_features(X_bytes)
    final_params, _ = train_mlp(Z_all, y, Z_all, y, best_h, best_lr, L2, BATCH, EPOCHS, rng)
    W1, b1, W2, b2 = final_params
    # Write weights: magic, d, H, C, then W1, b1, W2, b2 as float32 little-endian
    magic = 0x484D4C50  # "HMLP"
    d = HASH_SIZE
    H = best_h
    C = 65
    out = struct.pack("<4i", magic, d, H, C)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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

static uint32_t fnv1a_32(const unsigned char *data, int len) {
    uint32_t h = 0x811c9dc5;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h;
}

#define HASH_SIZE 2048
#define MAX_NGRAM 4
#define CONTEXT_LEN 16

static void compute_features(const unsigned char *ctx, float *feats) {
    memset(feats, 0, HASH_SIZE * sizeof(float));
    for (int L = 1; L <= MAX_NGRAM; L++) {
        for (int i = 0; i <= CONTEXT_LEN - L; i++) {
            uint32_t h = fnv1a_32(ctx + i, L) % HASH_SIZE;
            feats[h] += 1.0f;
        }
    }
    // Normalize
    float sum = 0.0f;
    for (int i = 0; i < HASH_SIZE; i++) sum += feats[i];
    if (sum > 0.0f) {
        for (int i = 0; i < HASH_SIZE; i++) feats[i] /= sum;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x484D4C50) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != HASH_SIZE || C != 65 || H < 1 || H > 1024) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + (size_t)d * H + H + (size_t)H * C + C;
    if (nw != (long)expected * 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (size_t)d * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feats = malloc(HASH_SIZE * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != CONTEXT_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, CONTEXT_LEN); return 3; }
        compute_features(xi, feats);
        // hidden = ReLU(feats @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < d; j++) sum += feats[j] * W1[(size_t)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```