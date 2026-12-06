```hypothesis
Family: label-embed-mlp (position-specific embeddings + 1-hidden-layer ReLU MLP).
Why: Character-level prediction benefits from distributed representations (embeddings) that capture similarity between characters, and a hidden layer models non-linear interactions across positions. Kneser-Ney is strong but cannot generalize across similar contexts; embeddings allow that.
Failure: If dev accuracy <= 0.5157 or inference cost exceeds label-kn significantly.
```

```python
import json, math, struct, sys, os

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np

SEED = 12345
E = 32          # embedding dimension
H = 128         # hidden size
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, E, H, C, rng):
    emb = rng.normal(0, 0.02, size=(d, 256, E)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), size=(H, d * E)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), size=(C, H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2

def forward(emb, W1, b1, W2, b2, X):
    N, d = X.shape
    idx = np.arange(d, dtype=np.int64)
    flat = emb[idx, X.T].transpose(1, 0, 2).reshape(N, d * E)
    hidden = flat @ W1.T + b1
    hidden = np.maximum(hidden, 0)
    logits = hidden @ W2.T + b2
    return logits, flat, hidden

def loss_and_grad(emb, W1, b1, W2, b2, X, y, L2):
    N = X.shape[0]
    logits, flat, hidden = forward(emb, W1, b1, W2, b2, X)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    grad_logits = probs
    grad_logits[np.arange(N), y] -= 1.0
    grad_logits /= N
    grad_W2 = grad_logits.T @ hidden + L2 * W2
    grad_b2 = grad_logits.sum(axis=0)
    grad_hidden = grad_logits @ W2
    grad_hidden[hidden <= 0] = 0.0
    grad_W1 = grad_hidden.T @ flat + L2 * W1
    grad_b1 = grad_hidden.sum(axis=0)
    grad_flat = grad_hidden @ W1
    grad_flat = grad_flat.reshape(N, X.shape[1], E)
    grad_emb = np.zeros_like(emb)
    for j in range(X.shape[1]):
        np.add.at(grad_emb[j], X[:, j], grad_flat[:, j, :])
    grad_emb += L2 * emb
    return grad_emb, grad_W1, grad_b1, grad_W2, grad_b2, probs

def accuracy(probs, y):
    return (probs.argmax(axis=1) == y).mean()

def train_loop(emb, W1, b1, W2, b2, X, y, X_val, y_val, rng, epochs, batch, lr, l2):
    n = X.shape[0]
    params = [emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_acc = -1.0
    best_epoch = 0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            grads = loss_and_grad(emb, W1, b1, W2, b2, xb, yb, l2)[:5]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        logits, _, _ = forward(emb, W1, b1, W2, b2, X_val)
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        acc = accuracy(probs, y_val)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]
    return best_epoch, best_params, best_acc

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_size = n // 5
    X_train, X_tune = X[:-tune_size], X[-tune_size:]
    y_train, y_tune = y[:-tune_size], y[-tune_size:]

    rng = np.random.default_rng(SEED)
    emb, W1, b1, W2, b2 = init_params(d, E, H, C, rng)
    best_epoch, best_params, best_acc = train_loop(emb, W1, b1, W2, b2, X_train, y_train, X_tune, y_tune, rng, MAX_EPOCHS, BATCH, LR, L2)

    rng2 = np.random.default_rng(SEED)
    emb, W1, b1, W2, b2 = init_params(d, E, H, C, rng2)
    params = [emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for epoch in range(best_epoch):
        order = rng2.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            grads = loss_and_grad(emb, W1, b1, W2, b2, xb, yb, L2)[:5]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x454D424C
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20
        + 4L * d * 256 * E
        + 4L * H * d * E
        + 4L * H
        + 4L * C * H
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)H * d * E;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)C * H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * E;
            float *dst = flat + (long)j * E;
            memcpy(dst, src, E * sizeof(float));
        }

        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            const float *w = W1 + (long)h * d * E;
            for (int f = 0; f < d * E; f++) sum += flat[f] * w[f];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            const float *w = W2 + (long)c * H;
            for (int h = 0; h < H; h++) sum += hidden[h] * w[h];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(flat); free(hidden); free(logits);
    return 0;
}
```