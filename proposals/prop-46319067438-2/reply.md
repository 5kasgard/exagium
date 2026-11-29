```hypothesis
Family: label-embed (embedding MLP). The task is next-character prediction from 16 context bytes. A linear model on one-hot bytes (label-linear) cannot capture cross-position interactions (e.g., "th" → 'e'). Learning a small embedding per byte-position and passing the summed embeddings through one ReLU layer adds expressive power with minimal parameters. We expect dev accuracy > 0.3375 (label-linear) at ~2× its instruction cost. Failure: dev accuracy ≤ 0.3375 or Ir/item > 15000.
```
```python
"""label-embed: embedding + one ReLU layer for next-byte prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
EPOCHS_GRID = 10
EPOCHS_FULL = 20
LR_GRID = [1e-3, 3e-3]
E_GRID = [16, 32]
H_GRID = [32, 64, 128]
L2 = 1e-4
VAL_FRAC = 0.2  # last 20% for tuning

rng = np.random.default_rng(SEED)

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, C, E, H):
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / E), (E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2

def forward(emb, W1, b1, W2, b2, X):
    n, d = X.shape
    # sum embeddings
    emb_sum = np.zeros((n, emb.shape[2]), np.float32)
    for j in range(d):
        emb_sum += emb[j, X[:, j]]
    hidden_pre = emb_sum @ W1 + b1
    hidden = np.maximum(hidden_pre, 0, dtype=np.float32)
    logits = hidden @ W2 + b2
    return emb_sum, hidden_pre, hidden, logits

def loss_and_grad(emb, W1, b1, W2, b2, X, y):
    n = X.shape[0]
    emb_sum, hidden_pre, hidden, logits = forward(emb, W1, b1, W2, b2, X)
    # softmax cross-entropy
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    loss = -np.log(np.maximum(probs[np.arange(n), y] + 1.0, 1e-12)).mean()  # not used, just for monitoring
    # gradients
    dW2 = hidden.T @ probs + L2 * W2
    db2 = probs.sum(0)
    dhidden = probs @ W2.T
    dhidden_pre = dhidden * (hidden_pre > 0)
    dW1 = emb_sum.T @ dhidden_pre + L2 * W1
    db1 = dhidden_pre.sum(0)
    demb_sum = dhidden_pre @ W1.T
    demb = np.zeros_like(emb)
    d = X.shape[1]
    for j in range(d):
        np.add.at(demb[j], X[:, j], demb_sum)
    demb += L2 * emb
    return demb, dW1, db1, dW2, db2

def accuracy(emb, W1, b1, W2, b2, X, y):
    _, _, _, logits = forward(emb, W1, b1, W2, b2, X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_split(X, y, emb, W1, b1, W2, b2, lr, epochs):
    n = X.shape[0]
    # Adam state
    params = [emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xi, yi = X[idx], y[idx]
            grads = loss_and_grad(emb, W1, b1, W2, b2, xi, yi)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(n * (1 - VAL_FRAC))
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_acc = -1.0
    best_cfg = None
    best_params = None

    for E in E_GRID:
        for H in H_GRID:
            for lr in LR_GRID:
                emb, W1, b1, W2, b2 = init_params(d, C, E, H)
                train_split(X_tr, y_tr, emb, W1, b1, W2, b2, lr, EPOCHS_GRID)
                acc = accuracy(emb, W1, b1, W2, b2, X_val, y_val)
                print(f"E={E} H={H} lr={lr} val_acc={acc:.4f}", file=sys.stderr)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (E, H, lr)
                    best_params = (emb.copy(), W1.copy(), b1.copy(), W2.copy(), b2.copy())

    E, H, lr = best_cfg
    emb, W1, b1, W2, b2 = best_params
    # retrain on full data
    train_split(X, y, emb, W1, b1, W2, b2, lr, EPOCHS_FULL)
    print(f"Final config: E={E} H={H} lr={lr}", file=sys.stderr)

    # write weights: magic, d, E, H, C, then embeddings[d][256][E], W1[E][H], b1[H], W2[H][C], b2[C]
    magic = 0x454D4245  # 'EMBE'
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x454D4245) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(emb_sum, 0, sizeof(float) * E);
        for (int j = 0; j < d; j++) {
            const float *row = emb + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) emb_sum[e] += row[e];
        }
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int e = 0; e < E; e++) sum += emb_sum[e] * W1[(long)e * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```