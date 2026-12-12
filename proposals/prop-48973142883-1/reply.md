```hypothesis
Family: label-mlp2h (two-hidden-layer MLP with learned per-position byte embeddings).
Why: Character-level language modeling benefits from modeling non-linear interactions between context bytes. A two-hidden-layer MLP (32→32 units) with position-specific embeddings can capture higher-order patterns than linear or single-layer models, while remaining extremely fast at inference (table lookups + two small matmuls). The learned embeddings adapt to the data, unlike fixed one-hot encodings.
Failure signal: If dev accuracy ≤ 0.5157 (label‑kn), the fixed 16‑byte context is insufficient for MLPs to surpass smoothed n‑grams, or the model capacity is still too low.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split, then retrained on all train)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS_TUNE = 20
EPOCHS_FULL = 50
H1, H2 = 32, 32  # hidden layer sizes


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_train_tune(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_size = int(n * tune_frac)
    return (X[:-tune_size], y[:-tune_size]), (X[-tune_size:], y[-tune_size:])


def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)


def forward(X, params):
    E, b1, W1, b2, W2, b3 = params
    d = X.shape[1]
    h = np.zeros((X.shape[0], H1), dtype=np.float32)
    for j in range(d):
        h += E[j][X[:, j]]
    h += b1
    h = np.maximum(h, 0)
    h = h @ W1 + b2
    h = np.maximum(h, 0)
    logits = h @ W2 + b3
    return logits


def backward(X, y, params, logits):
    E, b1, W1, b2, W2, b3 = params
    d = X.shape[0]
    # softmax + cross-entropy gradient
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(d), y] -= 1.0
    probs /= d

    # grad for output layer
    h2 = np.maximum((np.maximum(np.zeros((d, H1)), np.zeros((d, H1))) @ W1 + b2), 0)  # dummy, recompute
    # recompute hidden states
    h1 = np.zeros((d, H1), dtype=np.float32)
    for j in range(X.shape[1]):
        h1 += E[j][X[:, j]]
    h1 += b1
    h1_relu = np.maximum(h1, 0)
    h2 = h1_relu @ W1 + b2
    h2_relu = np.maximum(h2, 0)

    grad_W2 = h2_relu.T @ probs
    grad_b3 = probs.sum(axis=0)

    grad_h2 = probs @ W2.T
    grad_h2[h2 <= 0] = 0

    grad_W1 = h1_relu.T @ grad_h2
    grad_b2 = grad_h2.sum(axis=0)

    grad_h1 = grad_h2 @ W1.T
    grad_h1[h1 <= 0] = 0

    grad_b1 = grad_h1.sum(axis=0)
    grad_E = [np.zeros_like(E[j]) for j in range(X.shape[1])]
    for j in range(X.shape[1]):
        np.add.at(grad_E[j], X[:, j], grad_h1)

    # L2 regularization
    grad_W2 += L2 * W2
    grad_W1 += L2 * W1
    for j in range(len(E)):
        grad_E[j] += L2 * E[j]

    return grad_E, grad_b1, grad_W1, grad_b2, grad_W2, grad_b3


def adam_step(params, grads, state, t, lr):
    new_params = []
    new_state = []
    for p, g, (m, v) in zip(params, grads, state):
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        new_params.append(p)
        new_state.append((m, v))
    return new_params, new_state


def train_loop(X, y, params, state, epochs, rng):
    n = X.shape[0]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xi, yi = X[idx], y[idx]
            logits = forward(Xi, params)
            grads = backward(Xi, yi, params, logits)
            t += 1
            params, state = adam_step(params, grads, state, t, LR)
    return params, state


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    # Split for tuning
    (X_tr, y_tr), (X_tune, y_tune) = split_train_tune(X, y)

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    def init_params():
        E = [rng.normal(0, 0.01, (256, H1)).astype(np.float32) for _ in range(d)]
        b1 = np.zeros(H1, np.float32)
        W1 = rng.normal(0, math.sqrt(2.0 / H1), (H1, H2)).astype(np.float32)
        b2 = np.zeros(H2, np.float32)
        W2 = rng.normal(0, math.sqrt(2.0 / H2), (H2, C)).astype(np.float32)
        b3 = np.zeros(C, np.float32)
        return [E, b1, W1, b2, W2, b3]

    best_acc = -1
    best_params = None

    # Simple grid search over H1,H2 (here fixed, but could extend)
    for _ in range(1):  # only one config for now
        params = init_params()
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        params, state = train_loop(X_tr, y_tr, params, state, EPOCHS_TUNE, rng)
        logits = forward(X_tune, params)
        acc = accuracy(logits, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_params = params

    # Retrain on full data
    params = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    params, _ = train_loop(X, y, params, state, EPOCHS_FULL, rng)
    E, b1, W1, b2, W2, b3 = params

    # Write weights.bin: magic, d, H1, H2, C, then tables
    magic = 0x32504C4D  # '2PML' little-endian
    out = struct.pack("<5i", magic, d, H1, H2, C)
    for j in range(d):
        out += E[j].astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x32504C4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header\n"); return 3; }

    size_t expected = 20 +
        (size_t)d * 256 * H1 * 4 +
        (size_t)H1 * 4 +
        (size_t)H1 * H2 * 4 +
        (size_t)H2 * 4 +
        (size_t)H2 * C * 4 +
        (size_t)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *E = ptr; ptr += (size_t)d * 256 * H1;
    const float *b1 = ptr; ptr += H1;
    const float *W1 = ptr; ptr += (size_t)H1 * H2;
    const float *b2 = ptr; ptr += H2;
    const float *W2 = ptr; ptr += (size_t)H2 * C;
    const float *b3 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(h1, b1, H1 * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = E + ((size_t)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += e[u];
        }
        for (int u = 0; u < H1; u++) if (h1[u] < 0) h1[u] = 0;

        for (int v = 0; v < H2; v++) {
            float sum = b2[v];
            for (int u = 0; u < H1; u++) sum += h1[u] * W1[(size_t)u * H2 + v];
            h2[v] = sum > 0 ? sum : 0;
        }

        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W2[(size_t)v * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```