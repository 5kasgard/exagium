```hypothesis
Family: label-tanh-mlp. A one-hidden-layer MLP with tanh activation on normalized pixel values.
Optdigits pixels are ordinal 0-16; tanh captures smooth nonlinearities better than ReLU for small values.
Tuning hidden size (4-16) on the last 20% of train should beat linear (0.961) at similar cost.
Failure: if dev accuracy ≤ 0.961 or inference cost exceeds label-linear by >2x.
```

```python
"""label-tanh-mlp: one-hidden-layer MLP with tanh, per-pixel normalization, Adam.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H_CANDIDATES = [4, 8, 12, 16]
MAGIC = 0x54424C33  # 'TBL3'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, std):
    return ((X.astype(np.float32) - mean) / std).astype(np.float32)


def train_mlp(Z, y, H, epochs, batch, lr, l2, rng):
    n, d = Z.shape
    C = 10
    # Glorot init for tanh
    limit1 = math.sqrt(6.0 / (d + H))
    limit2 = math.sqrt(6.0 / (H + C))
    W1 = rng.uniform(-limit1, limit1, (d, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.uniform(-limit2, limit2, (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            # forward
            pre_h = z @ W1 + b1
            h = np.tanh(pre_h)
            logits = h @ W2 + b2
            # softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            dlogits = (probs / len(yy)).astype(np.float32)
            # backward
            dW2 = h.T @ dlogits + l2 * W2
            db2 = dlogits.sum(axis=0)
            dh = dlogits @ W2.T
            dpre_h = dh * (1 - h * h)
            dW1 = z.T @ dpre_h + l2 * W1
            db1 = dpre_h.sum(axis=0)
            grads = [dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W1, b1, W2, b2


def accuracy(Z, y, W1, b1, W2, b2):
    pre_h = Z @ W1 + b1
    h = np.tanh(pre_h)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # tune H on validation split
    mean_tr = X_tr.mean(axis=0).astype(np.float32)
    std_tr = X_tr.std(axis=0).astype(np.float32)
    std_tr[std_tr == 0] = 1.0
    Z_tr = normalize(X_tr, mean_tr, std_tr)
    Z_val = normalize(X_val, mean_tr, std_tr)

    epochs_tune = min(MAX_EPOCHS, math.ceil(SAMPLES / len(y_tr)))
    best_H, best_acc = H_CANDIDATES[0], -1.0
    for H in H_CANDIDATES:
        W1, b1, W2, b2 = train_mlp(Z_tr, y_tr, H, epochs_tune, BATCH, LR, L2, rng)
        acc = accuracy(Z_val, y_val, W1, b1, W2, b2)
        if acc > best_acc:
            best_acc, best_H = acc, H

    # final training on all data
    mean_all = X.mean(axis=0).astype(np.float32)
    std_all = X.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    Z_all = normalize(X, mean_all, std_all)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W1, b1, W2, b2 = train_mlp(Z_all, y, best_H, epochs_full, BATCH, LR, L2, rng)

    # build lookup tables T[d][256][H]
    d = X.shape[1]
    H = best_H
    C = card["classes"]
    T = np.empty((d, 256, H), dtype=np.float32)
    for j in range(d):
        norm_vals = (np.arange(256, dtype=np.float32) - mean_all[j]) / std_all[j]
        T[j] = norm_vals[:, None] * W1[j]  # (256, H)

    # write weights.bin
    header = struct.pack("<4i", MAGIC, d, H, C)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(T.astype("<f4").tobytes())
        f.write(b1.astype("<f4").tobytes())
        f.write(W2.astype("<f4").tobytes())
        f.write(b2.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```

```c
/* label-tanh-mlp inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: one byte class (0-9). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54424C33) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden_pre = malloc(sizeof(float) * H);
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(hidden_pre, b1, sizeof(float) * H);
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) hidden_pre[h] += t[h];
        }
        for (int h = 0; h < H; h++) hidden[h] = tanhf(hidden_pre[h]);
        memcpy(scores, b2, sizeof(float) * C);
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += hv * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```