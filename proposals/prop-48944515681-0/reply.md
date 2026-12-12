```hypothesis
Family: label-elm (Extreme Learning Machine with fixed random hidden layer).
Why: A linear model on random ReLU features adds non-linearity with minimal inference cost (one matrix multiply + ReLU). The fixed random projection (deterministic seed) requires only output-layer training, which is fast and deterministic. On optdigits, 64 ordinal pixel features should benefit from a modest non-linear expansion; 32 hidden units should beat linear (0.9613) while staying well below mlp16's cost.
Failure signal: If dev accuracy ≤ 0.9613 or instructions/item exceed label-mlp16 (8686), the family does not improve the trade-off.
```

```python
"""label-elm: Extreme Learning Machine with fixed random hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes ordinal features by z-scoring on training data.
Hidden layer: fixed random weights (Xavier) and biases (uniform), ReLU activation.
Output layer: linear (softmax) trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs≈600k/n).
Hyperparameter H (hidden units) chosen on last 20% of train.in (tuning split).
Weights file: magic 0x314D4C45, d, H, C; float32 mean[d], std[d], W1[d*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H_CHOICES = [8, 16, 32, 64]  # tuning grid
MAX_H = max(H_CHOICES)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode_ordinal(X, mean, std):
    return ((X - mean) / std).astype(np.float32)

def train_linear(Z, y, C, rng):
    n, k = Z.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_all)
    tune_size = n // 5
    train_size = n - tune_size

    # Fixed random hidden layer (generated once for MAX_H)
    rng_fixed = np.random.default_rng(12345)
    W1_full = (rng_fixed.normal(0, 1, (d, MAX_H)) * math.sqrt(1.0 / d)).astype(np.float32)
    b1_full = rng_fixed.uniform(-1, 1, MAX_H).astype(np.float32)

    best_H, best_acc = H_CHOICES[0], -1.0
    for H in H_CHOICES:
        # Split
        X_tr, y_tr = X_all[:train_size], y_all[:train_size]
        X_tu, y_tu = X_all[train_size:], y_all[train_size:]
        # Encode on train split
        mean = X_tr.mean(axis=0).astype(np.float64)
        std = X_tr.std(axis=0).astype(np.float64)
        std[std == 0] = 1.0
        Z_tr = encode_ordinal(X_tr, mean, std)
        Z_tu = encode_ordinal(X_tu, mean, std)
        # Hidden activations
        H_tr = np.maximum(Z_tr @ W1_full[:, :H] + b1_full[:H], 0, dtype=np.float32)
        H_tu = np.maximum(Z_tu @ W1_full[:, :H] + b1_full[:H], 0, dtype=np.float32)
        # Train output layer
        rng = np.random.default_rng(SEED)
        W2, b2 = train_linear(H_tr, y_tr, C, rng)
        # Evaluate
        scores = H_tu @ W2 + b2
        pred = scores.argmax(axis=1)
        acc = (pred == y_tu).mean()
        if acc > best_acc:
            best_acc, best_H = acc, H

    # Final training on all data with best_H
    mean = X_all.mean(axis=0).astype(np.float64)
    std = X_all.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    Z_all = encode_ordinal(X_all, mean, std)
    H_all = np.maximum(Z_all @ W1_full[:, :best_H] + b1_full[:best_H], 0, dtype=np.float32)
    rng = np.random.default_rng(SEED)
    W2, b2 = train_linear(H_all, y_all, C, rng)

    # Write weights
    W1 = W1_full[:, :best_H]
    b1 = b1_full[:best_H]
    out = struct.pack("<Iiii", 0x314D4C45, d, best_H, C)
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
/* label-elm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (ordinal). Output record: 1 byte (class index). */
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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x314D4C45) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hd = (int32_t *)(wb + 4);
    int d = hd[0], H = hd[1], C = hd[2];
    if (d != 64 || C != 10 || H < 1 || H > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * (2 * d + d * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 3);
    const float *std = mean + d;
    const float *W1 = std + d;
    const float *b1 = W1 + (long)d * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Encode
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            v = (v - mean[j]) / std[j];
            // Compute hidden layer on the fly
            for (int h = 0; h < H; h++) hidden[h] = b1[h];
        }
        // Hidden layer: ReLU(W1^T * x + b1)
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            v = (v - mean[j]) / std[j];
            const float *w1j = W1 + (long)j * H;
            for (int h = 0; h < H; h++) hidden[h] += v * w1j[h];
        }
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;
        // Output layer
        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            const float *w2h = W2 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += hv * w2h[c];
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```