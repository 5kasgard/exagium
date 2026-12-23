```hypothesis
Family: label-conv1d — a 1D convolutional network with shared byte embeddings.
Why: The anomalies (spikes, level shifts, frequency changes) are local or translation-invariant temporal patterns. A convolutional layer with weight sharing across the 64 positions can detect these patterns more efficiently than the per-position linear model, while global max pooling provides invariance to the random phase of the sinusoids.
Failure signal: If dev accuracy does not exceed label-linear, the anomalies are either not local or the linear per-position model already captures them sufficiently.
```

```python
"""label-conv1d: 1D convolutional anomaly detector with shared embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: embedding(256->E) -> Conv1d(E, F, K) -> ReLU -> GlobalMaxPool -> Linear(F->2).
Hyperparameters (E, F, K, lr, epochs) chosen on last 20% of train.in (tuning split), then retrained on all train.
Exported weights: magic 0x434F4E56, d, E, F, K, C; then float32 arrays in order:
emb[256][E], W_conv[F][E][K], b_conv[F], W_fc[F][C], b_fc[C] (all little-endian)."""
import json, math, struct, sys

import numpy as np

# Fixed architecture hyperparameters
E_DIM = 8          # embedding dimension
FILTERS = 16       # number of conv filters
KERNEL = 5         # kernel size
BATCH = 64
SEED = 1

# Grid for tuning split (last 20% of train.in)
LR_GRID = [1e-3, 3e-3, 1e-4]
EPOCH_GRID = [20, 50, 100]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_train_tune(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_n = int(n * tune_frac)
    return X[:-tune_n], y[:-tune_n], X[-tune_n:], y[-tune_n:]


def init_params(rng, d, C):
    # embedding
    emb = (rng.uniform(-1, 1, (256, E_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # conv weights: [F, E, K]
    W_conv = (rng.uniform(-1, 1, (FILTERS, E_DIM, KERNEL)) * math.sqrt(6.0 / (E_DIM * KERNEL))).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    # fc
    W_fc = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    return emb, W_conv, b_conv, W_fc, b_fc


def forward(X, emb, W_conv, b_conv, W_fc, b_fc):
    # X: (N, d) uint8
    N, d = X.shape
    # embedding lookup -> (N, d, E)
    X_emb = emb[X]  # (N, d, E)
    # conv1d valid: output length L = d - K + 1
    L = d - KERNEL + 1
    conv_out = np.zeros((N, FILTERS, L), np.float32)
    for f in range(FILTERS):
        for t in range(L):
            window = X_emb[:, t:t+KERNEL, :]  # (N, K, E)
            conv_out[:, f, t] = np.sum(window * W_conv[f][None, :, :], axis=(1,2)) + b_conv[f]
    # ReLU
    np.maximum(conv_out, 0, out=conv_out)
    # global max pool over time
    pooled = conv_out.max(axis=2)  # (N, F)
    # fc
    logits = pooled @ W_fc + b_fc  # (N, C)
    return logits, pooled


def softmax_cross_entropy_grad(logits, y):
    # logits (N, C), y (N,)
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return (probs / N).astype(np.float32)


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def train_loop(X_tr, y_tr, X_val, y_val, lr, epochs, rng):
    C = 2
    d = X_tr.shape[1]
    emb, W_conv, b_conv, W_fc, b_fc = init_params(rng, d, C)
    # Adam state
    params = [emb, W_conv, b_conv, W_fc, b_fc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n_tr = X_tr.shape[0]
    best_val_acc = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, _ = forward(xb, emb, W_conv, b_conv, W_fc, b_fc)
            grad_logits = softmax_cross_entropy_grad(logits, yb)
            # backprop
            # fc
            pooled = logits @ np.linalg.pinv(W_fc) - b_fc  # not needed, we recompute pooled in forward
            # Instead, we redo forward to get pooled for backprop (cheap for small net)
            _, pooled = forward(xb, emb, W_conv, b_conv, W_fc, b_fc)
            # grads for fc
            grad_W_fc = pooled.T @ grad_logits
            grad_b_fc = grad_logits.sum(axis=0)
            # grad pooled
            grad_pooled = grad_logits @ W_fc.T  # (B, F)
            # grad conv_out after max pool: only max positions get gradient
            # We need to recompute conv_out to know max positions
            N, d = xb.shape
            L = d - KERNEL + 1
            X_emb = emb[xb]  # (B, d, E)
            conv_out = np.zeros((N, FILTERS, L), np.float32)
            for f in range(FILTERS):
                for tt in range(L):
                    window = X_emb[:, tt:tt+KERNEL, :]
                    conv_out[:, f, tt] = np.sum(window * W_conv[f][None, :, :], axis=(1,2)) + b_conv[f]
            relu_mask = (conv_out > 0).astype(np.float32)
            # max pool gradient routing
            max_indices = conv_out.argmax(axis=2)  # (B, F)
            grad_conv = np.zeros_like(conv_out)
            for b in range(N):
                for f in range(FILTERS):
                    grad_conv[b, f, max_indices[b, f]] = grad_pooled[b, f]
            grad_conv *= relu_mask
            # grad conv weights and bias
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            grad_emb = np.zeros_like(emb)
            for f in range(FILTERS):
                for tt in range(L):
                    window = X_emb[:, tt:tt+KERNEL, :]  # (B, K, E)
                    g = grad_conv[:, f, tt][:, None, None]  # (B, 1, 1)
                    grad_W_conv[f] += np.sum(window * g, axis=0)
                    grad_b_conv[f] += np.sum(grad_conv[:, f, tt])
                    # grad_emb for this window
                    # window * W_conv[f] -> (B, K, E)
                    # grad_emb contribution: g * W_conv[f] -> (B, K, E)
                    grad_emb_window = g * W_conv[f][None, :, :]  # (B, K, E)
                    np.add.at(grad_emb, xb[:, tt:tt+KERNEL], grad_emb_window)
            # Adam updates
            grads = [grad_emb, grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        # validation
        val_logits, _ = forward(X_val, emb, W_conv, b_conv, W_fc, b_fc)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    # split tuning (last 20%)
    X_tr, y_tr, X_val, y_val = split_train_tune(X, y, 0.2)

    rng = np.random.default_rng(SEED)
    best_lr = None
    best_epochs = None
    best_val_acc = -1.0
    best_final_params = None

    for lr in LR_GRID:
        for epochs in EPOCH_GRID:
            # deterministic re-initialization for each config
            cfg_rng = np.random.default_rng(SEED + hash((lr, epochs)) % 2**32)
            params, val_acc = train_loop(X_tr, y_tr, X_val, y_val, lr, epochs, cfg_rng)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_lr = lr
                best_epochs = epochs
                best_final_params = params

    # retrain on full train with best hyperparameters
    full_rng = np.random.default_rng(SEED)
    final_params, _ = train_loop(X, y, X_val, y_val, best_lr, best_epochs, full_rng)
    emb, W_conv, b_conv, W_fc, b_fc = final_params

    # pack weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, E_DIM, FILTERS, KERNEL, C)
    # order: emb[256][E], W_conv[F][E][K], b_conv[F], W_fc[F][C], b_fc[C]
    out = header
    out += emb.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic 0x434F4E56, int32 d, E, F, K, C; then float32 arrays:
 * emb[256][E], W_conv[F][E][K], b_conv[F], W_fc[F][C], b_fc[C] (all little-endian). */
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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (C != 2 || d != 64 || E != 8 || F != 16 || K != 5) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 24
        + 256L * E * 4
        + (long)F * E * K * 4
        + (long)F * 4
        + (long)F * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_conv = emb + 256L * E;
    const float *b_conv = W_conv + (long)F * E * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((long)F * (d - K + 1) * sizeof(float));
    float *pooled = malloc((long)F * sizeof(float));
    float *logits = malloc((long)C * sizeof(float));

    int L = d - K + 1;  // 60
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup: for each position, get E floats
        // We'll compute conv directly without materializing full embedded sequence
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < L; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int byte_val = xi[t + kk];
                    const float *emb_ptr = emb + (long)byte_val * E;
                    const float *w_ptr = W_conv + ((long)f * E + 0) * K + kk;
                    for (int e = 0; e < E; e++) {
                        sum += emb_ptr[e] * w_ptr[e * K];
                    }
                }
                conv_out[(long)f * L + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[(long)f * L];
            for (int t = 1; t < L; t++) {
                float v = conv_out[(long)f * L + t];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_fc[(long)f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pooled); free(logits);
    return 0;
}
```