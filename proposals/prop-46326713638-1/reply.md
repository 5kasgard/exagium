```hypothesis
Family: label-linear-onehot. One-hot encodes each of the 64 pixels (0..16) into 17 binary features, then trains a linear (logistic regression) model. This captures per-pixel non‑linearities that ordinal z‑scoring misses, while inference remains extremely fast (only 640 additions per item). Hyper‑parameters (learning rate, L2) are chosen on the last 20% of train.in, then the model is retrained on all data. If dev accuracy does not exceed label‑linear (0.9613), it indicates the pixel intensities are already well‑modelled linearly or the extra capacity overfits.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameter grid for tuning on the validation split
LR_GRID = [1e-2, 3e-3, 1e-3]
L2_GRID = [1e-4, 1e-3, 1e-2]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 1
CATEGORIES = 17  # pixel values 0..16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def one_hot_encode(X, d, cat):
    """X: (n, d) uint8 -> (n, d*cat) float32"""
    n = X.shape[0]
    Z = np.zeros((n, d * cat), dtype=np.float32)
    for j in range(d):
        vals = X[:, j]
        Z[np.arange(n), j * cat + vals] = 1.0
    return Z

def train_logistic(Z, y, C, lr, l2, epochs, batch, rng):
    n, k = Z.shape
    W = np.zeros((k, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            gW = z.T @ grad + l2 * W
            gb = grad.sum(axis=0)
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * gW * gW
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * gb * gb
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
            b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)
    return W, b

def accuracy(Z, y, W, b):
    logits = Z @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = n // 5
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]
    train_Z = one_hot_encode(train_X, d, CATEGORIES)
    val_Z = one_hot_encode(val_X, d, CATEGORIES)
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_W = best_b = None
    best_lr = best_l2 = None
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / train_X.shape[0]))
    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_logistic(train_Z, train_y, C, lr, l2, epochs, BATCH, rng)
            acc = accuracy(val_Z, val_y, W, b)
            if acc > best_acc:
                best_acc = acc
                best_W, best_b = W.copy(), b.copy()
                best_lr, best_l2 = lr, l2
    full_Z = one_hot_encode(X, d, CATEGORIES)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng = np.random.default_rng(SEED)
    final_W, final_b = train_logistic(full_Z, y, C, best_lr, best_l2, epochs_full, BATCH, rng)
    feature_dim = d * CATEGORIES
    magic = 0x4F4E4548
    header = struct.pack("<5i", magic, d, C, CATEGORIES, feature_dim)
    out = header + final_W.astype("<f4").tobytes() + final_b.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4F4E4548) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], categories = hd[3], feature_dim = hd[4];
    if (d != 64 || C != 10 || categories != 17 || feature_dim != d * categories) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 20 + 4L * (feature_dim * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 5);
    const float *b = W + feature_dim * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            if (v >= categories) { fprintf(stderr, "pixel value out of range\n"); return 3; }
            const float *w = W + (j * categories + v) * C;
            for (int c = 0; c < C; c++) logits[c] += w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```