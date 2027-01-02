```hypothesis
Family: label-convnet (tiny 1-layer CNN with 3x3 kernels, ReLU, global average pooling, linear head).
Why: Optdigits 8x8 pixels have strong local spatial structure (strokes, loops) that linear models miss and fully-connected MLPs learn inefficiently. Weight-sharing convolutions exploit translation invariance with far fewer parameters (≈1KB weights) and ~5k MACs/item, far below label-gbdt's 41k Ir/item.
Failure signal: Dev accuracy ≤ 0.9791 or Ir/item ≥ 8686 (label-mlp16 cost).
```
```python
"""label-convnet: tiny CNN for 8x8 optdigits (1 conv layer 3x3, ReLU, GAP, linear).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Tunes K on last 20% of train, then retrains on all."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 3e-3, 1e-4, 64, 100
K_CANDIDATES = [8, 16, 32, 64]  # filters to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def load_data(card, in_path, key_path):
    X = np.frombuffer(b"".join(records(in_path)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(key_path)], dtype=np.int64)
    return X, y


def preprocess(X, mean=None, std=None):
    Xf = X.astype(np.float32)
    if mean is None:
        mean = Xf.mean(axis=0)
        std = Xf.std(axis=0) + 1e-6
    return (Xf - mean) / std, mean, std


def init_params(K, rng):
    # K filters, 3x3, 1 input channel
    W = (rng.normal(0, math.sqrt(2.0 / 9), (K, 3, 3))).astype(np.float32)
    b = np.zeros(K, np.float32)
    V = (rng.normal(0, math.sqrt(2.0 / K), (K, 10))).astype(np.float32)
    c = np.zeros(10, np.float32)
    return W, b, V, c


def forward(X, W, b, V, c):
    # X: (N, 64) normalized
    N = X.shape[0]
    Ximg = X.reshape(N, 8, 8)
    # Conv valid 3x3 -> 6x6
    H = np.zeros((N, K, 6, 6), np.float32)
    for ki in range(K):
        for di in range(3):
            for dj in range(3):
                H[:, ki] += Ximg[:, di:di+6, dj:dj+6] * W[ki, di, dj]
    H += b.reshape(1, K, 1, 1)
    H = np.maximum(H, 0)  # ReLU
    # Global average pool
    h = H.mean(axis=(2, 3))  # (N, K)
    # Linear
    logits = h @ V + c
    return logits, h, H


def loss_grad(logits, y):
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N  # dL/dlogits


def backward(dlogits, h, H, X, W, V, L2):
    N, K = h.shape
    # dV, dc
    dV = h.T @ dlogits + L2 * V
    dc = dlogits.sum(axis=0)
    # dh
    dh = dlogits @ V.T  # (N, K)
    # dH (after GAP)
    dH = dh[:, :, None, None] / 36.0  # (N, K, 1, 1) broadcast to (N, K, 6, 6)
    # ReLU grad
    dH *= (H > 0)
    # dW, db
    Ximg = X.reshape(N, 8, 8)
    dW = np.zeros_like(W)
    for ki in range(K):
        for di in range(3):
            for dj in range(3):
                dW[ki, di, dj] = (dH[:, ki] * Ximg[:, di:di+6, dj:dj+6]).sum(axis=0)
    dW += L2 * W
    db = dH.sum(axis=(0, 2, 3))
    return dW, db, dV, dc


def train_split(X, y, K, epochs, rng):
    W, b, V, c = init_params(K, rng)
    params = [W, b, V, c]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, h, H = forward(xb, W, b, V, c)
            dlogits = loss_grad(logits, yb)
            dW, db, dV, dc = backward(dlogits, h, H, xb, W, V, L2)
            grads = [dW, db, dV, dc]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b, V, c


def eval_acc(X, y, W, b, V, c):
    logits, _, _ = forward(X, W, b, V, c)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X, y = load_data(card, sys.argv[2], sys.argv[3])
    C = card["classes"]
    assert C == 10
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    # Preprocess on full training set (for final retrain), but for tuning use train-split stats
    X_tr_norm, mean, std = preprocess(X_tr)
    X_va_norm = (X_va.astype(np.float32) - mean) / std

    best_K, best_acc = K_CANDIDATES[0], -1.0
    for K in K_CANDIDATES:
        rng = np.random.default_rng(SEED + K)
        epochs = min(MAX_EPOCHS, math.ceil(600000 / len(X_tr)))
        W, b, V, c = train_split(X_tr_norm, y_tr, K, epochs, rng)
        acc = eval_acc(X_va_norm, y_va, W, b, V, c)
        if acc > best_acc:
            best_acc, best_K = acc, K

    # Retrain on all data with best_K
    X_all_norm, mean, std = preprocess(X)
    rng = np.random.default_rng(SEED + best_K)
    epochs = min(MAX_EPOCHS, math.ceil(600000 / n))
    W, b, V, c = train_split(X_all_norm, y, best_K, epochs, rng)

    # Save weights: magic, d, K, C, mean[64], std[64], W[K,3,3], b[K], V[K,C], c[C]
    magic = 0x434E5631  # 'CNV1'
    d = 64
    out = struct.pack("<4i", magic, d, best_K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += c.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-convnet inference: ./infer weights.bin in.rec N
 * 8x8 input, 3x3 conv, ReLU, global average pool, linear to 10 classes. */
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
    float *pf = (float *)wb;
    uint32_t magic = *(uint32_t *)wb;
    if (nw < 16 || magic != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t *hi = (int32_t *)wb;
    int d = hi[1], K = hi[2], C = hi[3];
    if (d != 64 || C != 10 || K <= 0 || K > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 64*2*4 + K*9*4 + K*4 + K*C*4 + C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = pf + 4;
    const float *std  = mean + 64;
    const float *W    = std + 64;           // [K][3][3]
    const float *b    = W + K*9;            // [K]
    const float *V    = b + K;              // [K][C]
    const float *c    = V + K*C;            // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xnorm[64];
    float H[256][6][6];  // max K=256, 6x6
    float h_pool[256];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < 64; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];
        // conv 3x3 valid -> 6x6 per filter
        for (int ki = 0; ki < K; ki++) {
            const float *wk = W + ki*9;
            for (int u = 0; u < 6; u++) {
                for (int v = 0; v < 6; v++) {
                    float sum = b[ki];
                    for (int di = 0; di < 3; di++) {
                        for (int dj = 0; dj < 3; dj++) {
                            int idx = (u+di)*8 + (v+dj);
                            sum += xnorm[idx] * wk[di*3 + dj];
                        }
                    }
                    H[ki][u][v] = sum > 0.0f ? sum : 0.0f;  // ReLU
                }
            }
            // global average pool
            float pool = 0.0f;
            for (int u = 0; u < 6; u++)
                for (int v = 0; v < 6; v++)
                    pool += H[ki][u][v];
            h_pool[ki] = pool / 36.0f;
        }
        // linear
        for (int cl = 0; cl < C; cl++) {
            float sum = c[cl];
            for (int ki = 0; ki < K; ki++)
                sum += h_pool[ki] * V[ki*C + cl];
            logits[cl] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++)
            if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```