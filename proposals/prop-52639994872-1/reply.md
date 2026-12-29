```hypothesis
Family: label-quadratic. Quadratic features (squares and adjacent products) capture local interactions in the sinusoidal time series that a linear model misses, e.g., a spike creates large products with its neighbours. The model remains a fast linear classifier on 191 features. If dev accuracy does not beat label-linear, the linear model is already sufficient and the extra features overfit.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def expand_features(X_bytes):
    # X_bytes: (n, 64) uint8 -> dequantize to float in [-4, 4]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0
    n = X.shape[0]
    # Features: 64 original, 64 squares, 63 adjacent products
    feats = np.zeros((n, 64 + 64 + 63), dtype=np.float32)
    feats[:, :64] = X
    feats[:, 64:128] = X * X
    for i in range(63):
        feats[:, 128 + i] = X[:, i] * X[:, i+1]
    return feats

def softmax_grad(logits, yy):
    logits = logits - logits.max(axis=1, keepdims=True)
    P = np.exp(logits)
    P /= P.sum(axis=1, keepdims=True)
    P[np.arange(len(yy)), yy] -= 1.0
    return (P / len(yy)).astype(np.float32)

def train_step(Z, y, W, b, rng, state, t):
    n = Z.shape[0]
    order = rng.permutation(n)
    for s in range(0, n, BATCH):
        idx = order[s:s+BATCH]
        z, yy = Z[idx], y[idx]
        logits = z @ W + b
        g = softmax_grad(logits, yy)
        grad_W = z.T @ g + L2 * W
        grad_b = g.sum(0)
        t += 1
        for i, (p, gr) in enumerate(zip([W, b], [grad_W, grad_b])):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return t

def accuracy(Z, y, W, b):
    logits = Z @ W + b
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X_bytes.shape[1] == 64

    Z = expand_features(X_bytes)
    n, k = Z.shape

    # Tuning split: last 20% of train.in (file order)
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    Z_train, y_train = Z[train_idx], y[train_idx]
    Z_tune, y_tune = Z[tune_idx], y[tune_idx]

    # Standardize on train part
    mean = Z_train.mean(axis=0)
    std = Z_train.std(axis=0)
    std[std == 0] = 1.0
    Z_train = (Z_train - mean) / std
    Z_tune = (Z_tune - mean) / std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    state = [(np.zeros_like(W), np.zeros_like(W)), (np.zeros_like(b), np.zeros_like(b))]
    t = 0

    best_acc = 0
    best_epoch = 0
    best_W, best_b = W.copy(), b.copy()

    for epoch in range(1, min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx))) + 1):
        t = train_step(Z_train, y_train, W, b, rng, state, t)
        acc = accuracy(Z_tune, y_tune, W, b)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_W, best_b = W.copy(), b.copy()

    # Retrain on full training set for best_epoch epochs
    mean_full = Z.mean(axis=0)
    std_full = Z.std(axis=0)
    std_full[std_full == 0] = 1.0
    Z_full = (Z - mean_full) / std_full

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    state = [(np.zeros_like(W), np.zeros_like(W)), (np.zeros_like(b), np.zeros_like(b))]
    t = 0
    for _ in range(best_epoch):
        t = train_step(Z_full, y, W, b, rng, state, t)

    # Save weights
    magic = 0x51414452  # "QUAD"
    out = struct.pack("<4i", magic, k, C, 0)
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x51414452) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int k = hd[1], C = hd[2];
    if (C != 2) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16 + 4L * k * 2 + 4L * k * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 16);
    const float *std = mean + k;
    const float *W = std + k;
    const float *b = W + (long)k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * k);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }

        float X[64];
        for (int j = 0; j < 64; j++) X[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        int idx = 0;
        for (int j = 0; j < 64; j++) features[idx++] = X[j];
        for (int j = 0; j < 64; j++) features[idx++] = X[j] * X[j];
        for (int j = 0; j < 63; j++) features[idx++] = X[j] * X[j+1];

        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int f = 0; f < k; f++) {
            float val = (features[f] - mean[f]) / std[f];
            for (int c = 0; c < C; c++) logits[c] += val * W[(long)f * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(features);
    free(logits);
    free(wb);
    if (x) free(x);
    return 0;
}
```