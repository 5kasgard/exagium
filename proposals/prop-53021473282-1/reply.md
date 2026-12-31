```hypothesis
Family: label-cnn1d (1D CNN with byte embeddings). Anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per-byte model cannot capture. A small convolutional layer (kernel 3, 8 filters) over learned byte embeddings (dim 4) followed by global max-pooling and a dense layer should detect these patterns. If dev accuracy does not exceed label-linear by at least 1%, the family is not justified.
```

```python
"""label-cnn1d: 1D CNN with byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: embedding(256->E) -> Conv1d(E, F, K, stride=1, valid) -> ReLU -> GlobalMaxPool -> Dense(F->C)
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Exported weights: magic, d, E, F, K, C; then float32 arrays in order:
  emb[256*E], conv_w[F*K*E], conv_b[F], dense_w[F*C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning
GRID = [
    {"E": 4, "F": 8, "K": 3},
    {"E": 4, "F": 16, "K": 3},
    {"E": 8, "F": 8, "K": 3},
    {"E": 4, "F": 8, "K": 5},
]
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS_TUNE = 10
MAX_EPOCHS_FULL = 50
SAMPLES_PER_EPOCH = 600000  # for epoch count scaling


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(E, F, K, C, rng):
    # embedding: 256 x E
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    # conv weights: F x K x E
    conv_w = (rng.normal(0, math.sqrt(2.0 / (K * E)), (F, K, E))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # dense: F x C
    dense_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)
    return [emb, conv_w, conv_b, dense_w, dense_b]


def forward(params, X, training=True):
    """X: (N, d) uint8 bytes. Returns logits (N, C) and cache for backward."""
    emb, conv_w, conv_b, dense_w, dense_b = params
    N, d = X.shape
    E = emb.shape[1]
    F, K, _ = conv_w.shape
    C = dense_w.shape[1]

    # Embedding lookup: (N, d, E)
    X_emb = emb[X]  # (N, d, E)

    # im2col for convolution: (N, L, K*E) where L = d - K + 1
    L = d - K + 1
    cols = np.lib.stride_tricks.sliding_window_view(X_emb, (K, E), axis=(1, 2))  # (N, L, K, E)
    cols = cols.reshape(N, L, K * E)  # (N, L, K*E)

    # Convolution: (N, L, F)
    conv_out = np.einsum('nlk,fke->nlf', cols, conv_w.reshape(F, K * E)) + conv_b  # (N, L, F)

    # ReLU
    relu_out = np.maximum(conv_out, 0)

    # Global max pool over L: (N, F)
    pool_out = np.max(relu_out, axis=1)

    # Dense
    logits = pool_out @ dense_w + dense_b  # (N, C)

    cache = (X, X_emb, cols, conv_out, relu_out, pool_out)
    return logits, cache


def loss_and_grad(params, cache, logits, y):
    emb, conv_w, conv_b, dense_w, dense_b = params
    X, X_emb, cols, conv_out, relu_out, pool_out = cache
    N, d = X.shape
    E = emb.shape[1]
    F, K, _ = conv_w.shape
    C = dense_w.shape[1]

    # Softmax cross-entropy gradient
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    probs /= N  # (N, C)

    # Dense grads
    grad_dense_w = pool_out.T @ probs  # (F, C)
    grad_dense_b = probs.sum(axis=0)   # (C,)

    # Backprop to pool_out
    grad_pool = probs @ dense_w.T  # (N, F)

    # Backprop through max pool: route gradient to max positions
    grad_relu = np.zeros_like(relu_out)  # (N, L, F)
    max_idx = np.argmax(relu_out, axis=1)  # (N, F)
    for n in range(N):
        for f in range(F):
            grad_relu[n, max_idx[n, f], f] = grad_pool[n, f]

    # Backprop through ReLU
    grad_conv = grad_relu * (conv_out > 0)  # (N, L, F)

    # Backprop through convolution
    # grad_conv_w: (F, K*E)
    grad_conv_w = np.einsum('nlf,nlk->fk', grad_conv, cols.reshape(N, L, K * E))
    grad_conv_b = grad_conv.sum(axis=(0, 1))  # (F,)

    # Backprop to cols (N, L, K*E)
    grad_cols = np.einsum('nlf,fk->nlk', grad_conv, conv_w.reshape(F, K * E))
    grad_cols = grad_cols.reshape(N, L, K, E)

    # Backprop to X_emb (N, d, E) via sliding window view (accumulate)
    grad_X_emb = np.zeros_like(X_emb)
    # We need to add gradients from each window position to the corresponding input positions
    # This is the transpose of im2col: we can use np.add.at with indices
    # For simplicity, we loop over K (small)
    for k in range(K):
        grad_X_emb[:, k:k+L, :] += grad_cols[:, :, k, :]

    # Backprop to embedding: accumulate gradients for each byte value
    grad_emb = np.zeros_like(emb)
    # X is (N, d) of byte indices
    np.add.at(grad_emb, X.ravel(), grad_X_emb.reshape(-1, E))

    # Add L2 regularization
    grad_emb += L2 * emb
    grad_conv_w += L2 * conv_w
    grad_dense_w += L2 * dense_w

    return [grad_emb, grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]


def adam_update(params, grads, state, t, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
    new_params = []
    new_state = []
    for p, g, (m, v) in zip(params, grads, state):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
        new_params.append(p)
        new_state.append((m, v))
    return new_params, new_state


def evaluate(params, X, y):
    logits, _ = forward(params, X, training=False)
    preds = np.argmax(logits, axis=1)
    return np.mean(preds == y)


def train_model(X_train, y_train, X_val, y_val, config, rng, epochs):
    params = init_params(config["E"], config["F"], config["K"], 2, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X_train.shape[0]
    t = 0
    best_val = -1
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            logits, cache = forward(params, Xb)
            grads = loss_and_grad(params, cache, logits, yb)
            t += 1
            params, state = adam_update(params, grads, state, t)
        val_acc = evaluate(params, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Split: last 20% for tuning
    n = X.shape[0]
    split = int(0.8 * n)
    idx = np.arange(n)
    rng.shuffle(idx)
    train_idx, tune_idx = idx[:split], idx[split:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # Grid search on tuning split
    best_config = None
    best_val_acc = -1
    best_params = None
    for config in GRID:
        params, val_acc = train_model(X_train, y_train, X_tune, y_tune, config, rng, MAX_EPOCHS_TUNE)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_config = config
            best_params = params
        print(f"Config {config}: tune acc {val_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best config
    epochs_full = min(MAX_EPOCHS_FULL, math.ceil(SAMPLES_PER_EPOCH / n))
    final_params, _ = train_model(X, y, X_tune, y_tune, best_config, rng, epochs_full)
    print(f"Best config: {best_config}, final tune acc: {evaluate(final_params, X_tune, y_tune):.4f}", file=sys.stderr)

    # Pack weights
    emb, conv_w, conv_b, dense_w, dense_b = final_params
    E, F, K = best_config["E"], best_config["F"], best_config["K"]
    magic = 0x434E4E31  # 'CNN1' little-endian
    header = struct.pack("<6i", magic, d, E, F, K, C)
    # Flatten in order: emb (256*E), conv_w (F*K*E), conv_b (F), dense_w (F*C), dense_b (C)
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            dense_w.astype("<f4").tobytes() +
            dense_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E <= 0 || F <= 0 || K <= 0 || K > d) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 24
        + 4L * 256 * E
        + 4L * F * K * E
        + 4L * F
        + 4L * F * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + (long)F * K * E;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *X_emb = malloc(sizeof(float) * d * E);
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            memcpy(X_emb + j * E, e, E * sizeof(float));
        }

        // Convolution + ReLU
        int L = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + f * K * E;
            float b = conv_b[f];
            for (int l = 0; l < L; l++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    const float *xk = X_emb + (l + kk) * E;
                    const float *wk = wf + kk * E;
                    for (int e = 0; e < E; e++) sum += xk[e] * wk[e];
                }
                conv_out[l * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int l = 0; l < L; l++) {
                float v = conv_out[l * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * dense_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(X_emb); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```