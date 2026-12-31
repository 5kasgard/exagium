```hypothesis
Family: label-tiedmlp. A weight-shared MLP: each of the 64 time steps uses the same 256xH embedding table (bytes -> H-dim), ReLU, summed over time, then a linear layer to 2 classes. This exploits translation invariance of anomalies (spike, level shift, frequency change can appear anywhere) and reduces parameters vs. per-position linear model. Expect to beat label-linear on dev accuracy. If it does not, it suggests per-position normalization or non-shared features are critical for this quantization scheme.
```
```python
"""label-tiedmlp: weight-shared embedding + ReLU + sum + linear for anomaly detection.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid (chosen on last 20% of train.in)
H_CHOICES = [8, 16, 32, 64]
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
VAL_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(H, rng):
    # Embedding table: 256 x H
    E = (rng.uniform(-1, 1, (256, H)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # Linear layer: H x 2
    W = (rng.uniform(-1, 1, (H, 2)) * math.sqrt(6.0 / H)).astype(np.float32)
    b = np.zeros(2, np.float32)
    return [E, W, b]

def forward(params, X):
    E, W, b = params
    n = X.shape[0]
    # X: (n, 64) uint8
    # Embedding lookup: (n, 64, H)
    emb = E[X]          # (n, 64, H)
    emb = np.maximum(emb, 0)  # ReLU
    # Sum over time: (n, H)
    h = emb.sum(axis=1)
    # Linear: (n, 2)
    logits = h @ W + b
    return logits, h

def loss_grad(params, X, y):
    E, W, b = params
    n = X.shape[0]
    logits, h = forward(params, X)
    # Softmax cross-entropy gradient
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    # Gradient wrt W and b
    gW = h.T @ probs + L2 * W
    gb = probs.sum(axis=0)
    # Gradient wrt h
    gh = probs @ W.T          # (n, H)
    # Gradient wrt emb (before ReLU)
    gemb = np.zeros_like(E)
    # For each position, gh is added to the corresponding byte's embedding
    # We need to accumulate over positions: for each position j, byte value v, add gh[i] to gemb[v]
    # Vectorized: use np.add.at
    for j in range(X.shape[1]):
        np.add.at(gemb, X[:, j], gh)
    # ReLU mask
    emb = E[X]                # (n, 64, H)
    gemb *= (emb > 0)
    # L2 on E
    gemb += L2 * E
    return [gemb, gW, gb], logits

def accuracy(params, X, y):
    logits, _ = forward(params, X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(X, y, H, rng, epochs=MAX_EPOCHS, verbose=False):
    params = init_params(H, rng)
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    best_params = None
    best_acc = -1.0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            grads, _ = loss_grad(params, xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation accuracy (on the validation split provided externally)
        # We'll compute it outside and pass back.
    return params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = int(n * VAL_FRACTION)
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]

    rng = np.random.default_rng(SEED)
    best_H = None
    best_val_acc = -1.0
    best_params = None

    for H in H_CHOICES:
        # Use a deterministic seed per H
        model_rng = np.random.default_rng(SEED + H)
        params = init_params(H, model_rng)
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        local_best_acc = -1.0
        local_best_params = None
        for epoch in range(MAX_EPOCHS):
            order = model_rng.permutation(train_X.shape[0])
            for s in range(0, train_X.shape[0], BATCH):
                idx = order[s:s+BATCH]
                xb, yb = train_X[idx], train_y[idx]
                grads, _ = loss_grad(params, xb, yb)
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            val_acc = accuracy(params, val_X, val_y)
            if val_acc > local_best_acc:
                local_best_acc = val_acc
                local_best_params = [p.copy() for p in params]
        if local_best_acc > best_val_acc:
            best_val_acc = local_best_acc
            best_H = H
            best_params = local_best_params
        print(f"H={H} val_acc={local_best_acc:.4f}", file=sys.stderr)

    print(f"Selected H={best_H} with val_acc={best_val_acc:.4f}", file=sys.stderr)
    # Retrain on all data with the same number of epochs that gave best val? 
    # For simplicity, train on all data for MAX_EPOCHS with the same hyperparameters.
    final_rng = np.random.default_rng(SEED + best_H)
    final_params = init_params(best_H, final_rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in final_params]
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = final_rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            grads, _ = loss_grad(final_params, xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(final_params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    E, W, b = final_params
    d = card["input"]["bytes"]
    C = card["classes"]
    # Magic: 0x54494544 ("TIED")
    magic = 0x54494544
    header = struct.pack("<4i", magic, d, best_H, C)
    # Write E (256 x H), W (H x C), b (C) as little-endian float32
    out = header + E.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tiedmlp inference: ./infer weights.bin in.rec N
 * Input: N records of 64 bytes each. Output: N records of 1 byte (class 0/1).
 * Weights format: magic 0x54494544, d=64, H, C=2; then float32 E[256][H], W[H][2], b[2]. */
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
    if (nw < 16 || hd[0] != 0x54494544) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected d=%d C=%d\n", d, C); return 3; }
    long expected = 16 + 4L * (256L * H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *E = (const float *)(hd + 4);
    const float *W = E + 256L * H;
    const float *b = W + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = (float *)calloc(H, sizeof(float));
    float *scores = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Zero accumulator
        for (int h = 0; h < H; h++) acc[h] = 0.0f;
        // For each byte, add ReLU(E[byte][h])
        for (int j = 0; j < d; j++) {
            const float *row = E + (long)xi[j] * H;
            for (int h = 0; h < H; h++) {
                float v = row[h];
                if (v > 0.0f) acc[h] += v;
            }
        }
        // Linear layer
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            for (int c = 0; c < C; c++) scores[c] += ah * W[(long)h * C + c];
        }
        // Argmax
        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    free(acc); free(scores);
    return 0;
}
```