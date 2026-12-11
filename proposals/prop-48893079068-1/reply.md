```hypothesis
Factorized Embedding MLP (FEM): shared byte embeddings factorize the position-specific lookup tables (T[j][b] = E[b] @ W1[j]), strongly regularizing the first layer. Two residual ReLU blocks (h1=ReLU(sum T1[j][x_j]+b1); h2=ReLU(h1@W2+b2)+h1; logits=h2@W3+b3) capture compositional n-gram patterns with weight sharing across positions. Trained with AdamW, label smoothing 0.1, hyperparameters chosen on last 20% of train.in. Expected dev accuracy > 0.52; failure if ≤ 0.45.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
D = 64
H = 256
LR = 3e-3
L2 = 1e-4
LABEL_SMOOTH = 0.1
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


def softmax_ce_grad(logits, targets, eps):
    B, C = logits.shape
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    tgt = np.zeros((B, C), np.float32)
    tgt[np.arange(B), targets] = 1.0
    smooth = (1 - eps) * tgt + eps / C
    return ((probs - smooth) / B).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)

    E = rng.normal(0, 1 / math.sqrt(D), (256, D)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / D), (d, D, H)).astype(np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, H)).astype(np.float32)
    W3 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    b2 = np.zeros(H, np.float32)
    b3 = np.zeros(C, np.float32)

    params = [E, W1, W2, W3, b1, b2, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    best_val = -1.0
    best_params = None
    best_epoch = 0

    for epoch in range(max_epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            B = len(yb)

            h1_pre = np.tile(b1, (B, 1))
            for j in range(d):
                h1_pre += E[xb[:, j]] @ W1[j]
            h1 = np.maximum(h1_pre, 0)

            h2_pre = h1 @ W2 + b2
            h2 = np.maximum(h2_pre, 0) + h1

            logits = h2 @ W3 + b3

            g_logits = softmax_ce_grad(logits, yb, LABEL_SMOOTH)

            g_W3 = h2.T @ g_logits + L2 * W3
            g_b3 = g_logits.sum(0)
            g_h2 = g_logits @ W3.T
            g_h2_pre = g_h2 * (h2_pre > 0)
            g_h1 = g_h2 + g_h2_pre @ W2.T
            g_W2 = h1.T @ g_h2_pre + L2 * W2
            g_b2 = g_h2_pre.sum(0)
            g_h1_pre = g_h1 * (h1_pre > 0)
            g_b1 = g_h1_pre.sum(0)

            g_W1 = np.zeros_like(W1)
            g_E = np.zeros_like(E)
            for j in range(d):
                ej = E[xb[:, j]]
                g_W1[j] = ej.T @ g_h1_pre + L2 * W1[j]
                np.add.at(g_E, xb[:, j], g_h1_pre @ W1[j].T)

            grads = [g_E, g_W1, g_W2, g_W3, g_b1, g_b2, g_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        correct = 0
        for s in range(0, len(X_val), BATCH):
            xb, yb = X_val[s:s + BATCH], y_val[s:s + BATCH]
            B = len(yb)
            h1_pre = np.tile(b1, (B, 1))
            for j in range(d):
                h1_pre += E[xb[:, j]] @ W1[j]
            h1 = np.maximum(h1_pre, 0)
            h2 = np.maximum(h1 @ W2 + b2, 0) + h1
            logits = h2 @ W3 + b3
            correct += (logits.argmax(1) == yb).sum()
        val_acc = correct / len(X_val)

        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
            print(f"Epoch {epoch}: val_acc={val_acc:.4f} (best)", file=sys.stderr)
        else:
            print(f"Epoch {epoch}: val_acc={val_acc:.4f}", file=sys.stderr)

    print(f"Best epoch {best_epoch}, val_acc={best_val:.4f}", file=sys.stderr)

    E, W1, W2, W3, b1, b2, b3 = best_params
    params = [E, W1, W2, W3, b1, b2, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            h1_pre = np.tile(b1, (B, 1))
            for j in range(d):
                h1_pre += E[xb[:, j]] @ W1[j]
            h1 = np.maximum(h1_pre, 0)
            h2_pre = h1 @ W2 + b2
            h2 = np.maximum(h2_pre, 0) + h1
            logits = h2 @ W3 + b3

            g_logits = softmax_ce_grad(logits, yb, LABEL_SMOOTH)

            g_W3 = h2.T @ g_logits + L2 * W3
            g_b3 = g_logits.sum(0)
            g_h2 = g_logits @ W3.T
            g_h2_pre = g_h2 * (h2_pre > 0)
            g_h1 = g_h2 + g_h2_pre @ W2.T
            g_W2 = h1.T @ g_h2_pre + L2 * W2
            g_b2 = g_h2_pre.sum(0)
            g_h1_pre = g_h1 * (h1_pre > 0)
            g_b1 = g_h1_pre.sum(0)

            g_W1 = np.zeros_like(W1)
            g_E = np.zeros_like(E)
            for j in range(d):
                ej = E[xb[:, j]]
                g_W1[j] = ej.T @ g_h1_pre + L2 * W1[j]
                np.add.at(g_E, xb[:, j], g_h1_pre @ W1[j].T)

            grads = [g_E, g_W1, g_W2, g_W3, g_b1, g_b2, g_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    T1 = np.zeros((d, 256, H), np.float32)
    for j in range(d):
        T1[j] = E @ W1[j]

    magic = 0x46454D31
    out = struct.pack("<4i", magic, d, H, C)
    out += T1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()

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
    long nw, nx = 0, N =