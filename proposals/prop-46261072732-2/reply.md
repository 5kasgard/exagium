```hypothesis
Family: label-embed-mlp. Replace one-hot linear with learned byte embeddings (dim D) per position, then a ReLU hidden layer (size H) and output. Embeddings share statistical strength across the 65 vocabulary characters, capturing similarity (e.g., 'a' vs 'b') that one-hot cannot. The model has far fewer parameters (d*256*D + d*D*H + H*C) than label-linear (d*256*C) and computes faster (O(d*D*H + H*C) vs O(d*256*C)). Hyperparameters (D, H, lr, L2) are chosen on the last 20% tuning split, then retrained on all data. Failure: dev accuracy ≤ 0.3375 (label-linear) or inference cost ≥ label-linear.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
D_CHOICES = [8, 16, 32]
H_CHOICES = [32, 64, 128]
LR_CHOICES = [1e-3, 3e-3]
L2_CHOICES = [1e-4, 1e-5]
BATCH = 64
MAX_EPOCHS_TUNE = 30
PATIENCE = 5
MAX_EPOCHS_FULL = 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def forward(X, E, W1, b1, W2, b2):
    n, d = X.shape
    D = E.shape[2]
    emb = np.zeros((n, d * D), dtype=np.float32)
    for j in range(d):
        emb[:, j * D:(j + 1) * D] = E[j, X[:, j], :]
    hidden = emb @ W1 + b1
    np.maximum(hidden, 0, out=hidden)
    logits = hidden @ W2 + b2
    return logits, emb, hidden


def backward(X, y, emb, hidden, logits, W1, W2, b1, b2, E, L2):
    n = X.shape[0]
    d = X.shape[1]
    D = E.shape[2]
    H = W1.shape[1]
    C = W2.shape[1]

    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n

    grad_W2 = hidden.T @ probs + L2 * W2
    grad_b2 = probs.sum(axis=0)

    grad_hidden = probs @ W2.T
    grad_hidden[hidden <= 0] = 0

    grad_W1 = emb.T @ grad_hidden + L2 * W1
    grad_b1 = grad_hidden.sum(axis=0)

    grad_emb = grad_hidden @ W1.T
    grad_emb = grad_emb.reshape(n, d, D)
    grad_E = np.zeros_like(E)
    for j in range(d):
        np.add.at(grad_E[j], X[:, j], grad_emb[:, j, :])
    grad_E += L2 * E

    return grad_E, grad_W1, grad_b1, grad_W2, grad_b2


def adam_update(params, grads, state, t, lr):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9
        m += 0.1 * g
        v *= 0.999
        v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def train_loop(X, y, X_val, y_val, d, D, H, C, lr, l2, max_epochs, patience, rng):
    E = rng.uniform(-1, 1, (d, 256, D)).astype(np.float32) * math.sqrt(6.0 / (256 + D))
    W1 = rng.uniform(-1, 1, (d * D, H)).astype(np.float32) * math.sqrt(6.0 / (d * D))
    b1 = np.zeros(H, np.float32)
    W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
    b2 = np.zeros(C, np.float32)
    params = [E, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    best_val_acc = -1.0
    best_params = None
    wait = 0
    t = 0
    n = X.shape[0]

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, emb, hidden = forward(xb, E, W1, b1, W2, b2)
            grads = backward(xb, yb, emb, hidden, logits, W1, W2, b1, b2, E, l2)
            t += 1
            adam_update(params, grads, state, t, lr)
        val_logits, _, _ = forward(X_val, E, W1, b1, W2, b2)
        val_acc = np.mean(np.argmax(val_logits, axis=1) == y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    return best_params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    val_size = int(0.2 * X.shape[0])
    X_tr, y_tr = X[:-val_size], y[:-val_size]
    X_val, y_val = X[-val_size:], y[-val_size:]

    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_hp = None

    for D in D_CHOICES:
        for H in H_CHOICES:
            for lr in LR_CHOICES:
                for l2 in L2_CHOICES:
                    print(f"Trying D={D}, H={H}, lr={lr}, l2={l2}", file=sys.stderr)
                    _, acc = train_loop(X_tr, y_tr, X_val, y_val, d, D, H, C, lr, l2, MAX_EPOCHS_TUNE, PATIENCE, rng)
                    if acc > best_acc:
                        best_acc = acc
                        best_hp = (D, H, lr, l2)

    print(f"Best: D={best_hp[0]}, H={best_hp[1]}, lr={best_hp[2]}, l2={best_hp[3]}, val_acc={best_acc:.4f}", file=sys.stderr)

    D, H, lr, l2 = best_hp
    rng2 = np.random.default_rng(SEED)
    E = rng2.uniform(-1, 1, (d, 256, D)).astype(np.float32) * math.sqrt(6.0 / (256 + D))
    W1 = rng2.uniform(-1, 1, (d * D, H)).astype(np.float32) * math.sqrt(6.0 / (d * D))
    b1 = np.zeros(H, np.float32)
    W2 = rng2.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
    b2 = np.zeros(C, np.float32)
    params = [E, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]

    for _ in range(MAX_EPOCHS_FULL):
        order = rng2.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, emb, hidden = forward(xb, E, W1, b1, W2, b2)
            grads = backward(xb, yb, emb, hidden, logits, W1, W2, b1, b2, E, l2)
            t += 1
            adam_update(params, grads, state, t, lr)

    E, W1, b1, W2, b2 = params

    magic = 0x454D4244
    out = struct.pack("<5i", magic, d, D, H, C)
    out += E.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20
        + (long)d * 256 * D * sizeof(float)
        + (long)d * D * H * sizeof(float)
        + (long)H * sizeof(float)
        + (long)H * C * sizeof(float)
        + (long)C * sizeof(float);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W1 = E + (long)d * 256 * D;
    const float *b1 = W1 + (long)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            const float *e = E + ((long)j * 256 + xi[j]) * D;
            memcpy(emb_concat + j * D, e, D * sizeof(float));
        }
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < d * D; idx++) {
                sum += emb_concat[idx] * W1[(long)idx * H + h];
            }
            hidden[h] = sum > 0 ? sum : 0;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(emb_concat);
    free(hidden);
    free(logits);
    return 0;
}
```