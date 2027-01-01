```hypothesis
Family: convpool (1D CNN with global average pooling). The 64-sample windows contain local anomalies (spikes, level shifts, frequency changes) that are best detected by local filters. A small convolutional layer (16 filters, kernel 5) followed by global average pooling and a linear classifier should capture these patterns more effectively than per-byte linear models. If dev accuracy does not exceed label-linear, it indicates the anomalies are not locally structured or the linear model on raw bytes is already optimal.
```
```python
"""convpool: 1D CNN with global average pooling for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score -> 16 filters kernel 5 (valid) -> ReLU -> global avg pool -> linear (2 classes).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10
FILTERS = 16
KERNEL = 5
VALID_LEN = 64 - KERNEL + 1  # 60

rng = np.random.default_rng(SEED)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, std):
    return (X - mean) / std


def conv1d_valid(X, W, b):
    # X: (N, 64), W: (F, K), b: (F,) -> (N, F, 60)
    N = X.shape[0]
    F, K = W.shape
    out = np.zeros((N, F, VALID_LEN), dtype=np.float32)
    for f in range(F):
        for p in range(VALID_LEN):
            out[:, f, p] = X[:, p:p+K] @ W[f] + b[f]
    return out


def forward(X, mean, std, W_conv, b_conv, W_fc, b_fc):
    Xn = normalize(X, mean, std)  # (N, 64)
    conv = conv1d_valid(Xn, W_conv, b_conv)  # (N, F, 60)
    relu = np.maximum(conv, 0)
    pool = relu.mean(axis=2)  # (N, F)
    logits = pool @ W_fc + b_fc  # (N, 2)
    return logits, pool, relu, conv, Xn


def softmax_cross_entropy_grad(logits, y):
    # logits (N, C), y (N,) int
    N = logits.shape[0]
    max_log = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits - max_log)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N  # (N, C)


def train_epoch(X, y, mean, std, params, state, t):
    W_conv, b_conv, W_fc, b_fc = params
    m_Wc, v_Wc, m_bc, v_bc, m_Wf, v_Wf, m_bf, v_bf = state
    order = rng.permutation(len(X))
    for s in range(0, len(X), BATCH):
        idx = order[s:s+BATCH]
        xb, yb = X[idx], y[idx]
        logits, pool, relu, conv, Xn = forward(xb, mean, std, W_conv, b_conv, W_fc, b_fc)
        grad_logits = softmax_cross_entropy_grad(logits, yb)  # (B, 2)
        # FC gradients
        grad_W_fc = pool.T @ grad_logits + L2 * W_fc  # (F, 2)
        grad_b_fc = grad_logits.sum(axis=0) + L2 * b_fc  # (2,)
        # Pool gradients (B, F)
        grad_pool = grad_logits @ W_fc.T  # (B, F)
        # ReLU gradients: (B, F, 60)
        grad_relu = grad_pool[:, :, None] / VALID_LEN  # broadcast over positions
        grad_relu[relu <= 0] = 0
        # Conv gradients
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        for f in range(FILTERS):
            for p in range(VALID_LEN):
                grad_W_conv[f] += (Xn[idx, p:p+KERNEL].T @ grad_relu[:, f, p]) / BATCH
            grad_b_conv[f] = grad_relu[:, f, :].sum() / BATCH
        grad_W_conv += L2 * W_conv
        grad_b_conv += L2 * b_conv
        # Adam updates
        t += 1
        grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
        m_list = [m_Wc, m_bc, m_Wf, m_bf]
        v_list = [v_Wc, v_bc, v_Wf, v_bf]
        params_list = [W_conv, b_conv, W_fc, b_fc]
        for i, (p, gr, m, v) in enumerate(zip(params_list, grads, m_list, v_list)):
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return t


def evaluate(X, y, mean, std, params):
    logits, _, _, _, _ = forward(X, mean, std, *params)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = len(X_all)
    split = int(0.8 * N)  # first 80% train, last 20% tuning
    X_train, y_train = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]

    # Normalization stats from training portion
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    # Initialize parameters
    W_conv = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_fc = (rng.uniform(-1, 1, (FILTERS, 2)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b_fc = np.zeros(2, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [np.zeros_like(p) for p in params] * 2  # m and v for each

    best_val_acc = -1.0
    best_params = None
    t = 0
    patience = PATIENCE

    for epoch in range(MAX_EPOCHS):
        t = train_epoch(X_train, y_train, mean, std, params, state, t)
        val_acc = evaluate(X_val, y_val, mean, std, params)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            patience = PATIENCE
        else:
            patience -= 1
            if patience == 0:
                break

    # Retrain on all data with best hyperparameters (same architecture, just more data)
    # Recompute normalization on all data
    mean_all = X_all.mean(axis=0).astype(np.float32)
    std_all = X_all.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0

    # Reinitialize and train on all data for the same number of epochs as best epoch? Simpler: train for fixed epochs.
    # We'll just use the best_params as initialization and do a few more epochs on all data.
    params = best_params
    state = [np.zeros_like(p) for p in params] * 2
    t = 0
    for epoch in range(MAX_EPOCHS // 2):  # fine-tune
        t = train_epoch(X_all, y_all, mean_all, std_all, params, state, t)

    W_conv, b_conv, W_fc, b_fc = params

    # Write weights.bin
    # Magic: 0x434F4E50 ('CONP')
    # int32: d=64, F=16, K=5, C=2
    # floats: mean[64], std[64], W_conv[16*5], b_conv[16], W_fc[16*2], b_fc[2]
    magic = 0x434F4E50
    d, F, K, C = 64, FILTERS, KERNEL, 2
    header = struct.pack("<5i", magic, d, F, K, C)
    floats = np.concatenate([
        mean_all,
        std_all,
        W_conv.ravel(),
        b_conv,
        W_fc.ravel(),
        b_fc
    ]).astype(np.float32)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(floats.tobytes())


if __name__ == "__main__":
    main()
```
```c
/* convpool inference: ./infer weights.bin in.rec N
 * 1D CNN with global average pooling. Input: 64-byte records. Output: 1-byte class. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E50) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int VALID_LEN = d - K + 1;  // 60
    size_t expected_floats = 64 + 64 + F*K + F + F*C + C;
    if (nw != 20 + (long)expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *floats = (const float *)(wb + 20);
    const float *mean = floats;
    const float *std = mean + 64;
    const float *W_conv = std + 64;
    const float *b_conv = W_conv + F*K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(F * VALID_LEN * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // Convolution valid
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int p = 0; p < VALID_LEN; p++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    sum += x_norm[p + kk] * wf[kk];
                }
                conv_out[f * VALID_LEN + p] = sum > 0 ? sum : 0; // ReLU
            }
        }
        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int p = 0; p < VALID_LEN; p++) sum += conv_out[f * VALID_LEN + p];
            pool[f] = sum / VALID_LEN;
        }
        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_fc[f * C + c];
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