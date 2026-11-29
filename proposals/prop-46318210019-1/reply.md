```hypothesis
We propose a two-hidden-layer MLP family (label-mlp2h) with ReLU activations. The 8x8 pixel grid has local spatial structure; a deeper network can capture hierarchical features better than a single hidden layer. We tune hidden layer sizes (H1, H2) on the 20% tuning split (last 20% of train.in in file order) and retrain on all data. If dev accuracy does not exceed label-linear (0.9613) or is not competitive with label-mlp16 (0.9770), the hypothesis fails.
```

```python
"""Two-hidden-layer MLP for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: input (d) -> ReLU(H1) -> ReLU(H2) -> linear(C).
Hyperparameters (H1, H2) chosen on last 20% of train.in (tuning split).
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: int32 magic=0x4D4C5032, d, H1, H2, C; float32 W1[d][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Candidate architectures to try on tuning split
CANDIDATES = [(32, 16), (64, 32), (32, 32), (48, 24)]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_encode(X, types):
    """Return list of encoding matrices E_j (256 x width) and total width."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def forward(Z, params, H1, H2):
    """Params: W1, b1, W2, b2, W3, b3. Returns logits."""
    W1, b1, W2, b2, W3, b3 = params
    a1 = Z @ W1 + b1
    h1 = np.maximum(a1, 0)
    a2 = h1 @ W2 + b2
    h2 = np.maximum(a2, 0)
    logits = h2 @ W3 + b3
    return logits, (a1, h1, a2, h2)


def backward(Z, y, params, acts, H1, H2, C):
    W1, b1, W2, b2, W3, b3 = params
    a1, h1, a2, h2 = acts
    n = Z.shape[0]
    # Output gradient
    S = h2 @ W3 + b3
    S -= S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    P[np.arange(n), y] -= 1.0
    g3 = (P / n).astype(np.float32)
    # Gradients for W3, b3
    grad_W3 = h2.T @ g3 + L2 * W3
    grad_b3 = g3.sum(axis=0)
    # Backprop to h2
    gh2 = g3 @ W3.T
    # ReLU derivative for a2
    ga2 = gh2 * (a2 > 0)
    grad_W2 = h1.T @ ga2 + L2 * W2
    grad_b2 = ga2.sum(axis=0)
    # Backprop to h1
    gh1 = ga2 @ W2.T
    ga1 = gh1 * (a1 > 0)
    grad_W1 = Z.T @ ga1 + L2 * W1
    grad_b1 = ga1.sum(axis=0)
    return [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]


def train_model(Z, y, H1, H2, C, rng, epochs):
    k = Z.shape[1]
    # Xavier init
    W1 = (rng.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = Z.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits, acts = forward(z, params, H1, H2)
            grads = backward(z, yy, params, acts, H1, H2, C)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def evaluate(Z, y, params, H1, H2):
    logits, _ = forward(Z, params, H1, H2)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    # Precompute encodings on full training set (for final training) but we need tuning split first.
    # Split indices: last 20% for tuning
    n = X.shape[0]
    split = int(n * 0.8)
    idx_train = np.arange(split)
    idx_tune = np.arange(split, n)

    enc = zscore_encode(X, types)
    Z_full = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

    Z_train, y_train = Z_full[idx_train], y[idx_train]
    Z_tune, y_tune = Z_full[idx_tune], y[idx_tune]

    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(idx_train)))

    best_acc = -1.0
    best_params = None
    best_H1, best_H2 = None, None

    for H1, H2 in CANDIDATES:
        params = train_model(Z_train, y_train, H1, H2, C, rng, epochs)
        acc = evaluate(Z_tune, y_tune, params, H1, H2)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_H1, best_H2 = H1, H2

    # Retrain on all data with best architecture
    rng_final = np.random.default_rng(SEED)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    final_params = train_model(Z_full, y, best_H1, best_H2, C, rng_final, epochs_full)

    # Write weights.bin
    W1, b1, W2, b2, W3, b3 = final_params
    magic = 0x4D4C5032  # "MLP2"
    header = struct.pack("<5i", magic, d, best_H1, best_H2, C)
    # All arrays are float32 little-endian
    body = (W1.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes() +
            W3.astype("<f4").tobytes() +
            b3.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Two-hidden-layer MLP inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte class index.
 * Weights format: int32 magic=0x4D4C5032, d, H1, H2, C;
 * float32 W1[d][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]. */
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d < 1 || H1 < 1 || H2 < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *W1 = (const float *)(hd + 5);
    const float *b1 = W1 + (long)d * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1_buf = malloc(sizeof(float) * H1);
    float *h2_buf = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Layer 1: h1 = ReLU(x * W1 + b1)
        for (int j = 0; j < H1; j++) h1_buf[j] = b1[j];
        for (int p = 0; p < d; p++) {
            const float *w = W1 + (long)p * H1;
            unsigned char xp = xi[p];
            for (int j = 0; j < H1; j++) h1_buf[j] += w[j];
        }
        for (int j = 0; j < H1; j++) if (h1_buf[j] < 0.0f) h1_buf[j] = 0.0f;

        // Layer 2: h2 = ReLU(h1 * W2 + b2)
        for (int j = 0; j < H2; j++) h2_buf[j] = b2[j];
        for (int u = 0; u < H1; u++) {
            const float *w = W2 + (long)u * H2;
            float hu = h1_buf[u];
            for (int j = 0; j < H2; j++) h2_buf[j] += hu * w[j];
        }
        for (int j = 0; j < H2; j++) if (h2_buf[j] < 0.0f) h2_buf[j] = 0.0f;

        // Output layer: logits = h2 * W3 + b3
        for (int c = 0; c < C; c++) logits[c] = b3[c];
        for (int u = 0; u < H2; u++) {
            const float *w = W3 + (long)u * C;
            float hu = h2_buf[u];
            for (int c = 0; c < C; c++) logits[c] += hu * w[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```