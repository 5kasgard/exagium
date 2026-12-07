```hypothesis
Family: label-fm (Factorization Machines for tabular classification).
Why: Adult has mixed ordinal/categorical features with interactions (e.g., education×occupation). FM learns pairwise interactions via low-rank embeddings (O(d·k) cost), capturing non-linearities label-linear misses. Beats label-linear (0.8524) toward label-mlp16 (0.8591) at similar CPU cost (few k=8 embeddings). If dev accuracy ≤0.853 or Ir/item >1500, the model fails its goal.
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
TUNE_EPOCHS = 15
K_CHOICES = [4, 8, 16, 32]

def records(path):
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, k, epochs, seed):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    C = 2
    b = np.zeros(C, np.float32)
    W = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, k, C)).astype(np.float32)
    params = [b, W, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)
            logits = b + np.zeros((B, C), np.float32)
            S = np.zeros((B, k, C), np.float32)
            Q = np.zeros((B, k, C), np.float32)
            for j in range(d):
                xj = xb[:, j]
                logits += W[j, xj]
                V_j_x = V[j, xj]
                S += V_j_x
                Q += V_j_x * V_j_x
            interaction = 0.5 * np.sum(S * S - Q, axis=1)
            logits += interaction
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B
            db = dlogits.sum(axis=0)
            dW = np.zeros_like(W)
            dV = np.zeros_like(V)
            for j in range(d):
                xj = xb[:, j]
                np.add.at(dW[j], xj, dlogits)
                V_j_x = V[j, xj]
                for c in range(C):
                    S_c = S[:, :, c]
                    V_j_x_c = V_j_x[:, :, c]
                    grad = dlogits[:, c:c+1] * (S_c - V_j_x_c)
                    dV_j_c = dV[j, :, :, c]
                    np.add.at(dV_j_c, (xj[:, None], np.arange(k)), grad)
            db += L2 * b
            dW += L2 * W
            dV += L2 * V
            grads = [db, dW, dV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return b, W, V

def evaluate(X, y, b, W, V):
    n, d = X.shape
    k = V.shape[2]
    C = 2
    logits = b + np.zeros((n, C), np.float32)
    S = np.zeros((n, k, C), np.float32)
    Q = np.zeros((n, k, C), np.float32)
    for j in range(d):
        xj = X[:, j]
        logits += W[j, xj]
        V_j_x = V[j, xj]
        S += V_j_x
        Q += V_j_x * V_j_x
    interaction = 0.5 * np.sum(S * S - Q, axis=1)
    logits += interaction
    preds = np.argmax(logits, axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    val_size = n // 5
    train_size = n - val_size
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]
    best_k = K_CHOICES[0]
    best_acc = -1.0
    for k in K_CHOICES:
        b, W, V = train_model(X_train, y_train, k, TUNE_EPOCHS, SEED + k)
        acc = evaluate(X_val, y_val, b, W, V)
        if acc > best_acc:
            best_acc = acc
            best_k = k
    full_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    b, W, V = train_model(X, y, best_k, full_epochs, SEED)
    magic = 0x464D4C31
    out = struct.pack("<4i", magic, d, best_k, C)
    out += b.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || (k != 4 && k != 8 && k != 16 && k != 32)) {
        fprintf(stderr, "bad