```hypothesis
Family: label-conv1d – a tiny 1D CNN (kernel=5, 8 filters) with global average pooling and a linear head.
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; convolutions detect them translation-invariantly while global pooling summarises the whole 64-sample window. The model has ~100 parameters, so it trains fast and generalises better than a linear model on this structured time-series task.
Failure signal: If dev accuracy does not exceed label-linear by >1 % or inference cost exceeds 2× label-linear, the family is not justified.
```

```python
"""label-conv1d: 1D convolutional anomaly detector.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input 64 bytes -> normalise -> conv1d(8 filters, kernel=5, padding='same') -> ReLU
-> global average pooling -> linear(2) -> softmax.
Hyperparameters tuned on last 20% of train.in (rows 3200-3999), then retrained on all 4000 rows.
Weights format (little-endian):
  uint32 magic=0x434F4E56 ('CONV')
  int32  d=64, C=2, K=5, F=8
  float32 mean, std (global normalisation)
  float32 conv_w[F*K], conv_b[F], fc_w[F*C], fc_b[C]
"""
import json, math, struct, sys

import numpy as np

# Fixed architecture
K = 5          # kernel size
F = 8          # number of filters
C = 2          # classes
SEED = 1
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 5
LR_GRID = [0.001, 0.003, 0.01]
EPOCH_GRID = [20, 30, 40, 50, 60, 80, 100]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalise(X, mean, std):
    return (X.astype(np.float32) - mean) / std

def pad_same(x, k):
    # x: (N, L) -> pad (k//2) on both sides
    p = k // 2
    return np.pad(x, ((0,0),(p,p)), mode='constant')

def conv_forward(x, w, b):
    # x: (N, L) padded, w: (F, K), b: (F,)
    N, L = x.shape
    out = np.zeros((N, L - K + 1, F), dtype=np.float32)
    for f in range(F):
        for t in range(L - K + 1):
            out[:, t, f] = np.dot(x[:, t:t+K], w[f]) + b[f]
    return out  # (N, L_out, F)

def conv_backward(dout, x, w):
    # dout: (N, L_out, F), x: (N, L_padded), w: (F, K)
    N, L_pad = x.shape
    L_out = dout.shape[1]
    dw = np.zeros_like(w)
    db = np.zeros(F, dtype=np.float32)
    dx = np.zeros_like(x)
    for f in range(F):
        db[f] = dout[:, :, f].sum()
        for t in range(L_out):
            dw[f] += np.dot(dout[:, t, f], x[:, t:t+K])
            dx[:, t:t+K] += np.outer(dout[:, t, f], w[f])
    return dx, dw, db

def train_model(X_tr, y_tr, X_val, y_val, lr, epochs, rng):
    N, L = X_tr.shape
    # He init for conv, Xavier for fc
    w_conv = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    w_fc = rng.normal(0, math.sqrt(2.0 / (F + C)), (F, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    # Adam state
    params = [w_conv, b_conv, w_fc, b_fc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1
    best_params = None
    patience_ctr = 0

    for epoch in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X_tr[idx]          # (B, L)
            y = y_tr[idx]          # (B,)
            # forward
            x_pad = pad_same(x, K)
            conv_out = conv_forward(x_pad, w_conv, b_conv)   # (B, L, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)                 # (B, F)
            logits = pool_out @ w_fc + b_fc                  # (B, C)
            # softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient on logits
            dlogits = probs.copy()
            dlogits[np.arange(len(y)), y] -= 1.0
            dlogits /= len(y)
            # backprop fc
            dw_fc = pool_out.T @ dlogits
            db_fc = dlogits.sum(axis=0)
            dpool = dlogits @ w_fc.T                         # (B, F)
            # backprop pool (average)
            drelu = dpool[:, np.newaxis, :] / L              # (B, 1, F) broadcast to (B, L, F)
            # backprop ReLU
            drelu[conv_out <= 0] = 0
            # backprop conv
            dx_pad, dw_conv, db_conv = conv_backward(drelu, x_pad, w_conv)
            # Adam update
            grads = [dw_conv, db_conv, dw_fc, db_fc]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # validation accuracy
        x_val_pad = pad_same(X_val, K)
        conv_val = conv_forward(x_val_pad, w_conv, b_conv)
        relu_val = np.maximum(conv_val, 0)
        pool_val = relu_val.mean(axis=1)
        logits_val = pool_val @ w_fc + b_fc
        preds = logits_val.argmax(axis=1)
        val_acc = (preds == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                break

    return best_params, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    assert n == 4000

    # split: first 3200 train, last 800 validation (tuning split)
    split = 3200
    X_tr_bytes, X_val_bytes = X_bytes[:split], X_bytes[split:]
    y_tr, y_val = y[:split], y[split:]

    # compute normalisation stats on training split only
    mean = X_tr_bytes.mean().astype(np.float32)
    std = X_tr_bytes.std().astype(np.float32)
    if std == 0:
        std = 1.0

    X_tr = normalise(X_tr_bytes, mean, std)
    X_val = normalise(X_val_bytes, mean, std)

    rng = np.random.default_rng(SEED)

    # hyperparameter search
    best_lr = None
    best_epochs = None
    best_val_acc = -1
    best_params = None

    for lr in LR_GRID:
        for epochs in EPOCH_GRID:
            params, val_acc = train_model(X_tr, y_tr, X_val, y_val, lr, epochs, rng)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_lr = lr
                best_epochs = epochs
                best_params = params

    # retrain on full dataset with best hyperparameters
    mean_full = X_bytes.mean().astype(np.float32)
    std_full = X_bytes.std().astype(np.float32)
    if std_full == 0:
        std_full = 1.0
    X_full = normalise(X_bytes, mean_full, std_full)

    # dummy validation (not used) – we just train for best_epochs epochs without early stopping
    # Re-initialise with fixed seed for reproducibility
    rng_final = np.random.default_rng(SEED)
    # We'll train on full data for best_epochs epochs (no validation split)
    N_full = len(y)
    w_conv, b_conv, w_fc, b_fc = best_params  # use the best params as initialisation? Better to retrain from scratch.
    # Actually we should retrain from scratch with the best hyperparameters.
    # So we re-run train_model on full data with a dummy validation set (e.g., same as train) but without early stopping.
    # To keep it simple, we'll just continue training from best_params for a few more epochs? No, we must retrain from scratch.
    # Let's do a fresh training on full data with the same seed and fixed epochs.
    w_conv = rng_final.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    w_fc = rng_final.normal(0, math.sqrt(2.0 / (F + C)), (F, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [w_conv, b_conv, w_fc, b_fc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(best_epochs):
        order = rng_final.permutation(N_full)
        for s in range(0, N_full, BATCH):
            idx = order[s:s+BATCH]
            x = X_full[idx]
            yy = y[idx]
            x_pad = pad_same(x, K)
            conv_out = conv_forward(x_pad, w_conv, b_conv)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)
            logits = pool_out @ w_fc + b_fc
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs.copy()
            dlogits[np.arange(len(yy)), yy] -= 1.0
            dlogits /= len(yy)
            dw_fc = pool_out.T @ dlogits
            db_fc = dlogits.sum(axis=0)
            dpool = dlogits @ w_fc.T
            drelu = dpool[:, np.newaxis, :] / 64.0
            drelu[conv_out <= 0] = 0
            dx_pad, dw_conv, db_conv = conv_backward(drelu, x_pad, w_conv)
            grads = [dw_conv, db_conv, dw_fc, db_fc]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= best_lr * m_hat / (np.sqrt(v_hat) + eps)

    w_conv, b_conv, w_fc, b_fc = params

    # write weights.bin
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, C, K, F)
    body = struct.pack("<2f", mean_full, std_full)
    body += w_conv.astype("<f4").tobytes()
    body += b_conv.astype("<f4").tobytes()
    body += w_fc.astype("<f4").tobytes()
    body += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0 or 1) per record.
 * Weights format (little-endian):
 *   uint32 magic=0x434F4E56 ('CONV')
 *   int32  d=64, C=2, K=5, F=8
 *   float32 mean, std
 *   float32 conv_w[F*K], conv_b[F], fc_w[F*C], fc_b[C]
 */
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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], F = hd[4];
    if (d != 64 || C != 2 || K != 5 || F != 8) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 24 + 2*4 + (long)F*K*4 + F*4 + (long)F*C*4 + C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    float mean = ptr[0], std = ptr[1]; ptr += 2;
    const float *conv_w = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *fc_w = ptr; ptr += F * C;
    const float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *padded = malloc((d + K - 1) * sizeof(float));  // 68
    float *conv_out = malloc(d * F * sizeof(float));      // 64 * 8
    float *pool_sum = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalise and pad (2 zeros on each side)
        for (int j = 0; j < d; j++) {
            padded[j + K/2] = (xi[j] - mean) / std;
        }
        for (int j = 0; j < K/2; j++) {
            padded[j] = 0.0f;
            padded[d + K/2 + j] = 0.0f;
        }

        // convolution + ReLU, accumulate sum for global average pooling
        for (int f = 0; f < F; f++) pool_sum[f] = 0.0f;
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float val = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    val += padded[t + kk] * conv_w[f * K + kk];
                }
                if (val > 0.0f) pool_sum[f] += val;
            }
        }
        for (int f = 0; f < F; f++) pool_sum[f] /= d;

        // linear layer
        for (int c = 0; c < C; c++) {
            scores[c] = fc_b[c];
            for (int f = 0; f < F; f++) {
                scores[c] += pool_sum[f] * fc_w[f * C + c];
            }
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(padded); free(conv_out); free(pool_sum); free(scores);
    if (x) free(x);
    free(hd);
    return 0;
}
```