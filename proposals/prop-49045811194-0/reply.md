```hypothesis
A tiny MLP with one hidden layer of 8 ReLU units on z-scored 8x8 pixels adds minimal compute (≈600 multiply-adds vs 640 for linear) but captures essential non-linear stroke interactions. Tuning H on the last 20% of train.in (first 80% for training) and retraining on all data should yield >0.97 accuracy at <6000 Ir/item. If accuracy stays ≤0.9613, the 8x8 pixels lack learnable non-linearities at this scale.
```

```python
"""Tiny MLP (one hidden layer, H ReLU units) for fixed-size ordinal byte inputs.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Encodes each ordinal byte as z-score (mean, inv_std from training split).
Trains with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Chooses H from {4,8,16,32} on tuning split (last 20% of train.in in file order),
then retrains on all data. Exports: magic, d, H, C, mean[d], inv_std[d],
W1[d][H], b1[H], W2[H][C], b2[C] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
H_CANDIDATES = [4, 8, 16, 32]
MAGIC = 0x54494E59  # "TINY"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_mlp(X_tr, y_tr, X_va, y_va, H, C, rng):
    n, d = X_tr.shape
    # init
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_tr[idx], y_tr[idx]
            # forward
            a1 = z @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2
            g2 = softmax_grad(logits, yy)
            # backward
            gh = g2 @ W2.T * (a1 > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g2 + L2 * W2,
                g2.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # validation accuracy
    a1 = X_va @ W1 + b1
    h = np.maximum(a1, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    acc = (pred == y_va).mean()
    return acc, params


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X_all.shape[1], card["classes"]
    n = len(X_all)
    split = int(0.8 * n)
    X_tr, X_va = X_all[:split], X_all[split:]
    y_tr, y_va = y_all[:split], y_all[split:]

    # compute mean, inv_std on training split
    mu = X_tr.mean(axis=0).astype(np.float64)
    sd = X_tr.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    inv_std = (1.0 / sd).astype(np.float32)
    mu = mu.astype(np.float32)

    def encode(X):
        return ((X.astype(np.float32) - mu) * inv_std).astype(np.float32)

    X_tr_enc = encode(X_tr)
    X_va_enc = encode(X_va)

    rng = np.random.default_rng(SEED)
    best_H, best_acc, best_params = H_CANDIDATES[0], -1, None
    for H in H_CANDIDATES:
        acc, params = train_mlp(X_tr_enc, y_tr, X_va_enc, y_va, H, C, rng)
        if acc > best_acc:
            best_acc, best_H, best_params = acc, H, params

    # retrain on all data with best_H
    X_all_enc = encode(X_all)
    _, best_params = train_mlp(X_all_enc, y_all, X_all_enc[:1], y_all[:1], best_H, C, rng)  # dummy val
    W1, b1, W2, b2 = best_params

    # write weights
    out = struct.pack("<4i", MAGIC, d, best_H, C)
    out += mu.tobytes() + inv_std.tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Tiny MLP inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0..9).
 * Weights format (little-endian):
 *   uint32 magic (0x54494E59), int32 d, int32 H, int32 C
 *   float32 mean[d], inv_std[d]
 *   float32 W1[d][H] (row-major), float32 b1[H]
 *   float32 W2[H][C] (row-major), float32 b2[C] */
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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x54494E59) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t d = *(int32_t*)(wb + 4);
    int32_t H = *(int32_t*)(wb + 8);
    int32_t C = *(int32_t*)(wb + 12);
    if (C < 1 || C > 256 || H < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * d * 2 + 4L * (d * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float*)(wb + 16);
    const float *inv_std = mean + d;
    const float *W1 = (const float*)(inv_std + d);
    const float *b1 = W1 + d * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *out = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int u = 0; u < H; u++) h[u] = b1[u];
        for (int j = 0; j < d; j++) {
            float xj = (xi[j] - mean[j]) * inv_std[j];
            const float *w1j = W1 + j * H;
            for (int u = 0; u < H; u++) h[u] += xj * w1j[u];
        }
        for (int u = 0; u < H; u++) if (h[u] < 0.0f) h[u] = 0.0f;

        for (int c = 0; c < C; c++) out[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            const float *w2u = W2 + u * C;
            for (int c = 0; c < C; c++) out[c] += hu * w2u[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (out[c] > out[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```