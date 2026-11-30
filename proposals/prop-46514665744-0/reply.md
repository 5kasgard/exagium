```hypothesis
The family "label-embmlp" learns an embedding vector for every possible byte value (0-255) of all 14 columns, then feeds the concatenated embeddings into a one-hidden-layer ReLU MLP. This captures non-linear ordinal effects and cross-column interactions that label-linear's per-column linear encoding misses. Hyperparameters (embedding size E, hidden size H) are selected on the tuning split (last 20% of train.in). If dev accuracy does not exceed label-linear's 0.8524, it suggests the ordinal linear assumption is adequate or the extra capacity overfits the tuning split.
```

```python
"""label-embmlp: embeddings per column + one-hidden-layer MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split search
E_GRID = [8, 16, 32]
H_GRID = [16, 32, 64]
# Fixed training hyperparameters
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


def split_data(X, y, tune_frac=0.2):
    n = X.shape[0]
    n_tune = n // 5  # last 20%
    return (X[:-n_tune], y[:-n_tune], X[-n_tune:], y[-n_tune:])


def init_params(d, E, H, C, rng):
    # embeddings: list of d arrays (256, E)
    emb = [rng.uniform(-1, 1, (256, E)).astype(np.float32) * math.sqrt(6.0 / (256 + E)) for _ in range(d)]
    W1 = rng.uniform(-1, 1, (d * E, H)).astype(np.float32) * math.sqrt(6.0 / (d * E))
    b1 = np.zeros(H, np.float32)
    W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2


def forward(X_batch, emb, W1, b1, W2, b2, d, E, H):
    # X_batch: (bs, d) uint8
    bs = X_batch.shape[0]
    # gather embeddings
    X_emb = np.empty((bs, d * E), np.float32)
    for j in range(d):
        X_emb[:, j * E:(j + 1) * E] = emb[j][X_batch[:, j]]
    hidden_pre = X_emb @ W1 + b1
    hidden = np.maximum(hidden_pre, 0, dtype=np.float32)
    logits = hidden @ W2 + b2
    return X_emb, hidden_pre, hidden, logits


def loss_and_grad(X_batch, y_batch, emb, W1, b1, W2, b2, d, E, H, C):
    bs = X_batch.shape[0]
    X_emb, hidden_pre, hidden, logits = forward(X_batch, emb, W1, b1, W2, b2, d, E, H)
    # softmax cross-entropy
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    # gradient of loss w.r.t logits
    dlogits = probs.copy()
    dlogits[np.arange(bs), y_batch] -= 1.0
    dlogits /= bs
    # backprop
    dW2 = hidden.T @ dlogits + L2 * W2
    db2 = dlogits.sum(axis=0)
    dhidden = dlogits @ W2.T
    dhidden[hidden_pre <= 0] = 0.0
    dW1 = X_emb.T @ dhidden + L2 * W1
    db1 = dhidden.sum(axis=0)
    dX_emb = dhidden @ W1.T  # (bs, d*E)
    # scatter dX_emb into embedding gradients
    demb = [np.zeros_like(e) for e in emb]
    for j in range(d):
        vals = X_batch[:, j]
        grads_j = dX_emb[:, j * E:(j + 1) * E]
        np.add.at(demb[j], vals, grads_j)
    return demb, dW1, db1, dW2, db2


def train_model(X, y, E, H, seed, epochs, batch_size):
    d = X.shape[1]
    C = 2
    rng = np.random.default_rng(seed)
    emb, W1, b1, W2, b2 = init_params(d, E, H, C, rng)
    # Adam state
    params = [emb, W1, b1, W2, b2]
    # flatten for Adam
    flat_params = []
    shapes = []
    for p in params:
        if isinstance(p, list):
            for arr in p:
                flat_params.append(arr.ravel())
                shapes.append(arr.shape)
        else:
            flat_params.append(p.ravel())
            shapes.append(p.shape)
    m = [np.zeros_like(p) for p in flat_params]
    v = [np.zeros_like(p) for p in flat_params]
    t = 0
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            X_batch = X[idx]
            y_batch = y[idx]
            demb, dW1, db1, dW2, db2 = loss_and_grad(X_batch, y_batch, emb, W1, b1, W2, b2, d, E, H, C)
            # pack gradients
            grads = []
            for de in demb:
                grads.append(de.ravel())
            grads.append(dW1.ravel())
            grads.append(db1.ravel())
            grads.append(dW2.ravel())
            grads.append(db2.ravel())
            t += 1
            for i, (p, gr) in enumerate(zip(flat_params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # unpack back
            off = 0
            for j in range(d):
                sz = emb[j].size
                emb[j] = flat_params[off].reshape(emb[j].shape)
                off += 1
            W1 = flat_params[off].reshape(W1.shape); off += 1
            b1 = flat_params[off].reshape(b1.shape); off += 1
            W2 = flat_params[off].reshape(W2.shape); off += 1
            b2 = flat_params[off].reshape(b2.shape); off += 1
    return emb, W1, b1, W2, b2


def predict(X, emb, W1, b1, W2, b2, d, E, H):
    X_emb, _, hidden, logits = forward(X, emb, W1, b1, W2, b2, d, E, H)
    return logits.argmax(axis=1)


def write_weights(path, emb, W1, b1, W2, b2, d, E, H, C):
    magic = 0x454D4231  # "EMB1"
    header = struct.pack("<5i", magic, d, E, H, C)
    with open(path, "wb") as f:
        f.write(header)
        for j in range(d):
            f.write(emb[j].astype("<f4").tobytes())
        f.write(W1.astype("<f4").tobytes())
        f.write(b1.astype("<f4").tobytes())
        f.write(W2.astype("<f4").tobytes())
        f.write(b2.astype("<f4").tobytes())


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Split for tuning
    X_tr, y_tr, X_tune, y_tune = split_data(X, y)

    # Hyperparameter search on tuning split
    best_acc = -1.0
    best_E = E_GRID[0]
    best_H = H_GRID[0]
    # Use a fixed seed for each config to ensure determinism
    for i, E in enumerate(E_GRID):
        for j, H in enumerate(H_GRID):
            config_seed = 1000 + i * 10 + j
            n_tr = X_tr.shape[0]
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
            emb, W1, b1, W2, b2 = train_model(X_tr, y_tr, E, H, config_seed, epochs, BATCH)
            preds = predict(X_tune, emb, W1, b1, W2, b2, d, E, H)
            acc = (preds == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_E, best_H = E, H

    # Retrain on full data with best hyperparameters
    n_full = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_full))
    emb, W1, b1, W2, b2 = train_model(X, y, best_E, best_H, SEED, epochs, BATCH)
    write_weights(sys.argv[4], emb, W1, b1, W2, b2, d, best_E, best_H, C)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes. Output: 1 byte class index. */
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 14 || C != 2 || E <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)d * 256 * E + (long)d * E * H + H + (long)H * C + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden_in = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *output = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* gather embeddings */
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(hidden_in + j * E, src, E * sizeof(float));
        }
        /* hidden layer with ReLU */
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k_in = 0; k_in < d * E; k_in++) {
                sum += hidden_in[k_in] * W1[(long)k_in * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        /* output layer */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            output[c] = sum;
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (output[c] > output[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```