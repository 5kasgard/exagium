```hypothesis
Family: label-mlp32 (one-hidden-layer MLP with 32 ReLU units). The 8x8 optdigits pixels are ordinal (0..16); z-scoring per pixel preserves order while giving the MLP well-scaled inputs. A hidden layer of 32 units adds non-linear capacity beyond label-linear (0 hidden) and label-mlp16 (16 hidden), which should capture stroke interactions. Training uses Adam with early stopping on the tuning split (last 20% of train.in) to pick epochs, then retrains on all data. Weights are stored as raw parameters (mean, std, W1, b1, W2, b2) for a compact ~10 KB model and fast inference without giant lookup tables. Failure: dev accuracy ≤ 0.9613 (label-linear) or inference cost per item ≥ label-mlp16.
```
```python
"""label-mlp32: one-hidden-layer MLP (32 ReLU) for fixed-size byte items.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

H = 32
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 10  # early stopping on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_all.shape[1]

    # split: last 20% for tuning
    n = X_all.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_tu, y_tu = X_all[split:], y_all[split:]

    # encoding parameters on full training set (as per card: choose settings on tuning, then train on all)
    rng = np.random.default_rng(SEED)
    mean = np.zeros(d, np.float32)
    std = np.zeros(d, np.float32)
    for j in range(d):
        v = X_all[:, j].astype(np.float64)
        mean[j] = v.mean()
        std[j] = v.std() or 1.0

    def encode(X):
        Z = (X.astype(np.float32) - mean) / std
        return Z

    Z_tr = encode(X_tr)
    Z_tu = encode(X_tu)

    # init weights
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Z):
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
        return a, h, logits

    def loss_grad(Z, y):
        a, h, logits = forward(Z)
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        grad_logits = probs / len(y)
        grad_h = grad_logits @ W2.T
        grad_a = grad_h * (a > 0)
        grad_W1 = Z.T @ grad_a + L2 * W1
        grad_b1 = grad_a.sum(0)
        grad_W2 = h.T @ grad_logits + L2 * W2
        grad_b2 = grad_logits.sum(0)
        return [grad_W1, grad_b1, grad_W2, grad_b2], logits

    def accuracy(logits, y):
        return (logits.argmax(1) == y).mean()

    # Adam
    t = 0
    best_epoch = 0
    best_acc = -1.0
    best_params = None
    wait = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(Z_tr))
        for s in range(0, len(Z_tr), BATCH):
            idx = order[s:s + BATCH]
            grads, _ = loss_grad(Z_tr[idx], y_tr[idx])
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # evaluate on tuning split
        _, _, logits_tu = forward(Z_tu)
        acc = accuracy(logits_tu, y_tu)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # retrain on full data for best_epoch epochs
    Z_all = encode(X_all)
    # re-init
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(best_epoch):
        order = rng.permutation(len(Z_all))
        for s in range(0, len(Z_all), BATCH):
            idx = order[s:s + BATCH]
            grads, _ = loss_grad(Z_all[idx], y_all[idx])
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    W1, b1, W2, b2 = params

    # write weights.bin: magic, d, H, C, mean[d], std[d], W1[d*H], b1[H], W2[H*C], b2[C]
    magic = 0x4D4C5031  # "MLP1"
    out = struct.pack("<4I", magic, d, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-mlp32 infer.c: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels). Output record: 1 byte (class 0..9).
 * Weights format (little-endian):
 *   uint32 magic=0x4D4C5031, d, H, C
 *   float32 mean[d], std[d]
 *   float32 W1[d*H] (row-major), b1[H]
 *   float32 W2[H*C] (row-major), b2[C] */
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
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 16 || hd[0] != 0x4D4C5031) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 32 || C != 10) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *W1 = ptr; ptr += d * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += H * C;
    float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // hidden = ReLU( (x - mean)/std @ W1 + b1 )
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int j = 0; j < d; j++) {
            float v = (xi[j] - mean[j]) / std[j];
            if (v == 0.0f) continue;
            const float *w1j = W1 + j * H;
            for (int h = 0; h < H; h++) hidden[h] += v * w1j[h];
        }
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;

        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            if (hv == 0.0f) continue;
            const float *w2h = W2 + h * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w2h[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```