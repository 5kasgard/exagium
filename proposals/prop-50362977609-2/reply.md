```hypothesis
Family: label-cnn1d – a tiny 1D CNN with global max pooling.
Why: Anomalies (spikes, level shifts, frequency changes) are local or spectral patterns in 64-sample windows.
A linear model on per-sample z-scores cannot capture translation-invariant local features. A few convolutional filters
(kernel 5, 8 filters) followed by max-over-time pooling and a linear head should detect these patterns with very few
parameters (~66 floats) and low inference cost. If dev accuracy does not beat label-linear, the anomalies may be
global and not local, or the model overfits the 4000 training samples.
```
```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,) -> normalize to [-1,1] -> Conv1D(F=8, K=5, padding=2) -> ReLU -> GlobalMaxPool -> Linear(8,2).
Training: Adam, lr=1e-3, batch=64, epochs=50, L2=1e-4, deterministic seed=1.
Weights format: magic 0x434E4E31, d, F, K, C; then float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
F = 8          # number of filters
K = 5          # kernel size
PAD = K // 2   # padding to keep length 64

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
    assert d == 64

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5

    # Split last 20% for validation (tuning split)
    n = X.shape[0]
    val_split = int(n * 0.8)
    X_train, X_val = X[:val_split], X[val_split:]
    y_train, y_val = y[:val_split], y[val_split:]

    rng = np.random.default_rng(SEED)

    # He initialization for conv
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x, train=True):
        # x: (B, 64)
        B = x.shape[0]
        # Conv1D with padding
        x_pad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')
        # im2col
        cols = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (B, 64, K)
        # conv: (B, 64, K) @ (K, F) -> (B, 64, F)
        conv_out = np.einsum('bik,kf->bif', cols, conv_w) + conv_b  # (B, 64, F)
        relu_out = np.maximum(conv_out, 0)
        # Global max pool over time
        pooled = relu_out.max(axis=1)  # (B, F)
        logits = pooled @ fc_w + fc_b  # (B, C)
        return logits, pooled, relu_out, cols

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad, probs

    best_val_acc = -1
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, pooled, relu_out, cols = forward(xb)
            loss, grad_logits, _ = softmax_cross_entropy(logits, yb)

            # Backprop
            # fc_w: (F, C), fc_b: (C)
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)

            # pooled grad
            grad_pooled = grad_logits @ fc_w.T  # (B, F)

            # max pool grad: route to max positions
            grad_relu = np.zeros_like(relu_out)
            max_indices = relu_out.argmax(axis=1)  # (B, F)
            for b in range(len(xb)):
                for f in range(F):
                    grad_relu[b, max_indices[b, f], f] = grad_pooled[b, f]

            # ReLU grad
            grad_conv = grad_relu * (conv_out > 0)

            # conv_w grad: (B, 64, K) and (B, 64, F) -> (K, F)
            grad_conv_w = np.einsum('bik,bif->kf', cols, grad_conv) + L2 * conv_w
            grad_conv_b = grad_conv.sum(axis=(0,1))

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m = 0.9 * m + 0.1 * gr
                v = 0.999 * v + 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                state[i] = (m, v)

        # Validation accuracy
        val_logits, _, _, _ = forward(X_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full data with best hyperparameters? We'll just use the best_params from validation.
    # But we should retrain on full data for final model. However, the contract says:
    # "choose them on the card's tuning split only (last 20% of train.in, file order), then train on all of train."
    # So we need to retrain on all data with the chosen hyperparameters (which are fixed: F, K, LR, etc.).
    # We'll do a final training on all data starting from the best_params (or from scratch?).
    # Since we have no other hyperparameters to tune, we can just train on all data for EPOCHS epochs.
    # But we already trained on 80% for EPOCHS epochs. Let's do a fresh training on all data for EPOCHS epochs.
    # However, we must be deterministic. We'll re-initialize with the same seed and train on all data for EPOCHS epochs.
    # The validation split was only for choosing hyperparameters (like F, K). Since we fixed them, we can just train on all data.
    # We'll do a fresh training on all data with the same seed and same number of epochs.

    # Re-initialize with same seed
    rng = np.random.default_rng(SEED)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, relu_out, cols = forward(xb)
            loss, grad_logits, _ = softmax_cross_entropy(logits, yb)

            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w.T
            grad_relu = np.zeros_like(relu_out)
            max_indices = relu_out.argmax(axis=1)
            for b in range(len(xb)):
                for f in range(F):
                    grad_relu[b, max_indices[b, f], f] = grad_pooled[b, f]
            grad_conv = grad_relu * (conv_out > 0)
            grad_conv_w = np.einsum('bik,bif->kf', cols, grad_conv) + L2 * conv_w
            grad_conv_b = grad_conv.sum(axis=(0,1))

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m = 0.9 * m + 0.1 * gr
                v = 0.999 * v + 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                state[i] = (m, v)

    # Pack weights
    conv_w, conv_b, fc_w, fc_b = params
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic 0x434E4E31, d, F, K, C; float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int PAD = K / 2;
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1] and pad
        float xpad[64 + 2*PAD];
        for (int j = 0; j < PAD; j++) xpad[j] = 0.0f;
        for (int j = 0; j < d; j++) xpad[PAD + j] = (xi[j] - 127.5f) / 127.5f;
        for (int j = 0; j < PAD; j++) xpad[d + PAD + j] = 0.0f;

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += xpad[t + kk] * conv_w[f * K + kk];
                }
                float relu = sum > 0 ? sum : 0;
                if (relu > max_val) max_val = relu;
            }
            pooled[f] = max_val;
        }

        // FC layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```