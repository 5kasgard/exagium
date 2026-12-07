```hypothesis
Family: label-embmlp2 (two-layer MLP with per-position embeddings).
Why: The 16-byte context benefits from learned positional embeddings that capture local character interactions, while two ReLU layers model non-linear sequences better than linear or single-layer baselines. Embeddings reduce input dimensionality vs one-hot, allowing wider hidden layers within the same parameter budget.
Failure signal: Dev accuracy ≤ 0.5157 (label-kn) or inference cost > 2× label-linear.
```

```python
"""label-embmlp2: two-layer MLP with per-position embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: 16 positional embedding tables (256 x E), concat -> 16*E, then two ReLU layers (H1, H2), then linear to 65 classes.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all data.
Exported weights: magic 0x454D424C, d=16, E, H1, H2, C=65; float32 arrays in order:
  emb[16][256][E], W1[16*E][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Hyperparameter grid for tuning split
GRID = [(16, 64, 32), (16, 128, 64), (32, 64, 32), (32, 128, 64)]  # (E, H1, H2)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(d, E, H1, H2, C, rng):
    # embeddings: list of d arrays (256, E)
    emb = [(rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
           for _ in range(d)]
    # layer 1: (d*E) -> H1
    W1 = (rng.uniform(-1, 1, (d * E, H1)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    # layer 2: H1 -> H2
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    # output: H2 -> C
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    return [emb, W1, b1, W2, b2, W3, b3]


def forward(params, X_idx, d, E, H1, H2):
    emb, W1, b1, W2, b2, W3, b3 = params
    n = X_idx.shape[0]
    # concatenate embeddings
    cat = np.empty((n, d * E), np.float32)
    for j in range(d):
        cat[:, j * E:(j + 1) * E] = emb[j][X_idx[:, j]]
    # layer 1
    a1 = cat @ W1 + b1
    h1 = np.maximum(a1, 0, dtype=np.float32)
    # layer 2
    a2 = h1 @ W2 + b2
    h2 = np.maximum(a2, 0, dtype=np.float32)
    # output
    logits = h2 @ W3 + b3
    return logits, (cat, h1, h2)


def backward(params, cache, grad_logits, X_idx, d, E, H1, H2, L2):
    emb, W1, b1, W2, b2, W3, b3 = params
    cat, h1, h2 = cache
    n = grad_logits.shape[0]
    # output layer
    grad_W3 = h2.T @ grad_logits + L2 * W3
    grad_b3 = grad_logits.sum(0)
    grad_h2 = grad_logits @ W3.T
    # layer 2 ReLU
    grad_a2 = grad_h2 * (h2 > 0)
    grad_W2 = h1.T @ grad_a2 + L2 * W2
    grad_b2 = grad_a2.sum(0)
    grad_h1 = grad_a2 @ W2.T
    # layer 1 ReLU
    grad_a1 = grad_h1 * (h1 > 0)
    grad_W1 = cat.T @ grad_a1 + L2 * W1
    grad_b1 = grad_a1.sum(0)
    grad_cat = grad_a1 @ W1.T
    # embeddings
    grad_emb = [np.zeros_like(e) for e in emb]
    for j in range(d):
        np.add.at(grad_emb[j], X_idx[:, j], grad_cat[:, j * E:(j + 1) * E])
    return [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]


def softmax_cross_entropy_grad(logits, y):
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n


def accuracy(logits, y):
    return (logits.argmax(1) == y).mean()


def train_eval(params, X_tr, y_tr, X_va, y_va, d, E, H1, H2, C, rng, epochs):
    state = []
    for p in params:
        if isinstance(p, list):  # embeddings list
            state.append([(np.zeros_like(e), np.zeros_like(e)) for e in p])
        else:
            state.append((np.zeros_like(p), np.zeros_like(p)))
    t = 0
    n = X_tr.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi, yi = X_tr[idx], y_tr[idx]
            logits, cache = forward(params, xi, d, E, H1, H2)
            g = softmax_cross_entropy_grad(logits, yi)
            grads = backward(params, cache, g, xi, d, E, H1, H2, L2)
            t += 1
            # Adam update
            for i, (p, gr) in enumerate(zip(params, grads)):
                if isinstance(p, list):
                    for pe, gre, (m, v) in zip(p, gr, state[i]):
                        m *= 0.9; m += 0.1 * gre
                        v *= 0.999; v += 0.001 * gre * gre
                        pe -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
                else:
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # validation accuracy
    logits_va, _ = forward(params, X_va, d, E, H1, H2)
    return accuracy(logits_va, y_va)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_params = -1, None, None
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))

    for E, H1, H2 in GRID:
        params = init_params(d, E, H1, H2, C, rng)
        acc = train_eval(params, X_tr, y_tr, X_va, y_va, d, E, H1, H2, C, rng, epochs)
        if acc > best_acc:
            best_acc, best_cfg = acc, (E, H1, H2)
            best_params = params

    # retrain on full data with best config
    E, H1, H2 = best_cfg
    rng = np.random.default_rng(SEED)
    params = init_params(d, E, H1, H2, C, rng)
    train_eval(params, X, y, X, y, d, E, H1, H2, C, rng,
               min(MAX_EPOCHS, math.ceil(SAMPLES / n)))

    # serialize
    emb, W1, b1, W2, b2, W3, b3 = params
    out = struct.pack("<5i", 0x454D424C, d, E, H1, H2)
    for e in emb:
        out += e.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp2 inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: one byte class index (argmax). */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = 65;
    long expected = 20L + 4L * (16L * 256 * E + 16L * E * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 16L * 256 * E;
    const float *W1 = p; p += 16L * E * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (long)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (long)H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *cat = malloc(sizeof(float) * 16 * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(cat + j * E, e, E * sizeof(float));
        }
        // layer 1
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < 16 * E; v++) sum += cat[v] * W1[v * H1 + u];
            h1[u] = sum > 0 ? sum : 0;
        }
        // layer 2
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[v * H2 + u];
            h2[u] = sum > 0 ? sum : 0;
        }
        // output
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < H2; u++) sum += h2[u] * W3[u * C + c];
            logits[c] = sum;
        }
        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```