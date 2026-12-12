```hypothesis
A binned linear model (label-binlin) that discretizes each 0–16 pixel into 4 equal-width bins and learns a multinomial logistic regression on the one-hot binned features. This captures pixel-wise non-linearities (e.g. saturation at high counts) while keeping inference identical in cost to label-linear: one table lookup per pixel. It should exceed label-linear's 0.9613 dev accuracy by modelling non-linear pixel responses, and approach label-mlp16's 0.9770 with far fewer operations. If dev accuracy ≤ 0.965 the binning is too coarse or a linear combination of binned features is insufficient.
```
```python
"""label-binlin: binned linear model for ordinal byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes each pixel (0..16) into 4 bins [0-4],[5-8],[9-12],[13-16] via min(v//4,3),
one-hot per pixel -> 64*4=256 features. Trains linear softmax with Adam.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all.
Exported as table-family format (magic 0x54424C31, d=64, H=0, C=10)."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-3, 1e-2]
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


def bin_encode(X):
    """X: (n, 64) uint8 -> (n, 256) float32 one-hot over 4 bins per pixel."""
    n, d = X.shape
    Z = np.zeros((n, d * 4), dtype=np.float32)
    for j in range(d):
        bins = np.minimum(X[:, j] // 4, 3).astype(np.int32)  # 0..3
        Z[np.arange(n), j * 4 + bins] = 1.0
    return Z


def softmax_grad(logits, y):
    """Return gradient of cross-entropy w.r.t logits: (P - one_hot) / n."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    P = exp / exp.sum(axis=1, keepdims=True)
    P[np.arange(len(y)), y] -= 1.0
    return (P / len(y)).astype(np.float32)


def train_eval(Z_tr, y_tr, Z_va, y_va, lr, l2, rng):
    """Train on (Z_tr, y_tr), return validation accuracy."""
    n, k = Z_tr.shape
    C = 10
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + l2 * W
            grad_b = g.sum(0)
            t += 1
            # Adam updates
            mW = 0.9 * mW + 0.1 * grad_W
            vW = 0.999 * vW + 0.001 * grad_W * grad_W
            mb = 0.9 * mb + 0.1 * grad_b
            vb = 0.999 * vb + 0.001 * grad_b * grad_b
            W -= lr * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    # validation accuracy
    pred = (Z_va @ W + b).argmax(1)
    return (pred == y_va).mean(), W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    Z_tr = bin_encode(X_tr)
    Z_va = bin_encode(X_va)

    rng = np.random.default_rng(SEED)
    best_acc, best_W, best_b, best_lr, best_l2 = -1, None, None, None, None

    for lr in LR_GRID:
        for l2 in L2_GRID:
            acc, W, b = train_eval(Z_tr, y_tr, Z_va, y_va, lr, l2, rng)
            if acc > best_acc:
                best_acc, best_W, best_b, best_lr, best_l2 = acc, W.copy(), b.copy(), lr, l2

    # Retrain on all data with best hyperparameters
    Z_all = bin_encode(X)
    rng = np.random.default_rng(SEED)  # reset seed for deterministic final train
    _, final_W, final_b = train_eval(Z_all, y, Z_all, y, best_lr, best_l2, rng)

    # Expand to table format T[64][256][10]
    d, C = 64, 10
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        for v in range(256):
            if v <= 16:
                bin_idx = min(v // 4, 3)
                T[j, v] = final_W[j * 4 + bin_idx]
            # else leave as zeros (never occurs)

    # Write weights.bin
    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += final_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Table family (linear) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```