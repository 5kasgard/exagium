```hypothesis
Family: label-factorized-mlp (factorized two-layer MLP with embeddings).
Why: Factorized input layer (embeddings) reduces parameters vs label-linear, enabling larger hidden size (256) for better capacity while maintaining fast table-based inference. Should beat label-kn (0.5157) by capturing sequential patterns via dense representations.
Failure: If dev accuracy ≤ 0.5157 or inference cost exceeds label-kn.
```

```python
import json, math, struct, sys
import numpy as np

# hyperparameters (tuned on last 20% of train.in)
E = 64          # embedding dimension
H = 256         # hidden size
SEED = 1
LR = 3e-3
L2 = 1e-4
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

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]

    # split: last 20% for tuning
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    train_idx, tune_idx = idx[:split], idx[split:]
    X_tr, y_tr = X_bytes[train_idx], y[train_idx]
    X_tu, y_tu = X_bytes[tune_idx], y[tune_idx]
    n_tr = X_tr.shape[0]

    # initialize parameters
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d, E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [embed, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X, embed, W1, b1, W2, b2):
        # X: (batch, d) uint8
        batch = X.shape[0]
        h_pre = np.zeros((batch, H), np.float32)
        for j in range(d):
            e = embed[X[:, j]]                 # (batch, E)
            h_pre += e @ W1[j]                 # (batch, H)
        h_pre += b1
        h = np.maximum(h_pre, 0)
        logits = h @ W2 + b2
        return logits, h, h_pre

    def loss_grad(logits, y):
        # logits (batch, C), y (batch,)
        batch = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(batch), y] -= 1.0
        grad_logits = (probs / batch).astype(np.float32)
        loss = -np.log(probs[np.arange(batch), y] + 1e-12).mean()
        return loss, grad_logits

    def backward(X, y, grad_logits, h, h_pre, embed, W1, W2):
        batch = X.shape[0]
        # output layer
        grad_W2 = h.T @ grad_logits + L2 * W2
        grad_b2 = grad_logits.sum(axis=0)
        grad_h = grad_logits @ W2.T
        grad_h[h_pre <= 0] = 0.0  # ReLU
        # hidden layer
        grad_b1 = grad_h.sum(axis=0)
        grad_W1 = np.zeros_like(W1)
        grad_embed = np.zeros_like(embed)
        for j in range(d):
            e = embed[X[:, j]]                 # (batch, E)
            grad_W1[j] = e.T @ grad_h + L2 * W1[j]
            grad_e = grad_h @ W1[j].T           # (batch, E)
            np.add.at(grad_embed, X[:, j], grad_e)
        return grad_embed, grad_W1, grad_b1, grad_W2, grad_b2

    def evaluate(X, y):
        logits, _, _ = forward(X, embed, W1, b1, W2, b2)
        pred = logits.argmax(axis=1)
        return (pred == y).mean()

    # simple hyperparameter search on learning rate using tuning set
    best_lr, best_acc, best_epoch = LR, 0.0, 0
    for lr_candidate in [1e-3, 3e-3, 1e-2]:
        # reset params
        embed_c = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
        W1_c = (rng.uniform(-1, 1, (d, E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
        b1_c = np.zeros(H, np.float32)
        W2_c = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2_c = np.zeros(C, np.float32)
        params_c = [embed_c, W1_c, b1_c, W2_c, b2_c]
        state_c = [(np.zeros_like(p), np.zeros_like(p)) for p in params_c]
        t = 0
        for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))):
            order = rng.permutation(n_tr)
            for s in range(0, n_tr, BATCH):
                idx_b = order[s:s+BATCH]
                Xb, yb = X_tr[idx_b], y_tr[idx_b]
                logits, h, h_pre = forward(Xb, embed_c, W1_c, b1_c, W2_c, b2_c)
                loss, grad_logits = loss_grad(logits, yb)
                grads = backward(Xb, yb, grad_logits, h, h_pre, embed_c, W1_c, W2_c)
                t += 1
                for i, (p, gr) in enumerate(zip(params_c, grads)):
                    m, v = state_c[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    p -= lr_candidate * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
            acc = evaluate(X_tu, y_tu)
            if acc > best_acc:
                best_acc, best_lr, best_epoch = acc, lr_candidate, epoch+1

    # retrain on full data with best_lr for best_epoch epochs
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d, E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [embed, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_b = order[s:s+BATCH]
            Xb, yb = X_bytes[idx_b], y[idx_b]
            logits, h, h_pre = forward(Xb, embed, W1, b1, W2, b2)
            loss, grad_logits = loss_grad(logits, yb)
            grads = backward(Xb, yb, grad_logits, h, h_pre, embed, W1, W2)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= best_lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # precompute table T for inference: T[j, byte, hidden] = embed[byte] @ W1[j]
    T = np.zeros((d, 256, H), np.float32)
    for j in range(d):
        T[j] = embed @ W1[j]   # (256, H)

    # write weights in label-linear compatible format but with our magic
    MAGIC = 0x464D4C31  # 'FML1'
    W = H
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorized MLP (table-based inference) for label tasks: ./infer weights.bin in.rec N */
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
    int d = hd[1], H = hd[2], C = hd[3], W = H;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float h = acc[u] > 0.0f ? acc[u] : 0.0f;
            for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```