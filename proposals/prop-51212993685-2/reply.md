```hypothesis
Family: label-cnn1d (1D convolutional net with global max pooling).
Reason: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that 1D convolutions capture well; global max pooling aggregates the most salient anomaly signal across the 64-step window. The model is tiny (~66 parameters) so inference is fast and training is deterministic.
Failure sign: Dev accuracy not above label-linear, or instructions per item significantly higher.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte sequences.
train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then trained on all train)
SEED = 12345
LR = 0.01
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 10
F = 8          # number of filters
K = 5          # kernel size
PAD = 2        # padding to keep length 64
VALID_FRAC = 0.2  # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def decode_bytes(arr):
    # arr: (N, 64) uint8 -> (N, 64) float32 in [-4, 4]
    return (arr.astype(np.float32) / 255.0 * 8.0 - 4.0)

def init_params(rng, d, C):
    # conv weights: (F, K)
    W_conv = rng.normal(0, math.sqrt(2.0 / (K)), size=(F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # dense weights: (F, C)
    W_dense = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)
    return W_conv, b_conv, W_dense, b_dense

def forward(x, W_conv, b_conv, W_dense, b_dense):
    # x: (N, 64)
    N, d = x.shape
    # conv
    conv_out = np.zeros((N, d, F), np.float32)
    for f in range(F):
        for t in range(d):
            s = 0.0
            for k in range(K):
                idx = t + k - PAD
                if 0 <= idx < d:
                    s += x[:, idx] * W_conv[f, k]
            conv_out[:, t, f] = s + b_conv[f]
    # ReLU
    relu_out = np.maximum(conv_out, 0)
    # global max pooling over time
    pooled = relu_out.max(axis=1)  # (N, F)
    # dense
    logits = pooled @ W_dense + b_dense  # (N, C)
    return logits, pooled, relu_out, conv_out

def loss_and_grad(logits, y, pooled, relu_out, conv_out, x, W_conv, W_dense):
    N, C = logits.shape
    # softmax cross-entropy gradient
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    probs /= N  # dL/dlogits
    # dense grads
    dW_dense = pooled.T @ probs  # (F, C)
    db_dense = probs.sum(axis=0)  # (C,)
    # pooled grad
    dpooled = probs @ W_dense.T  # (N, F)
    # max pooling grad: route to max positions
    drelu = np.zeros_like(relu_out)
    for f in range(F):
        max_idx = relu_out[:, :, f].argmax(axis=1)  # (N,)
        drelu[np.arange(N), max_idx, f] = dpooled[:, f]
    # ReLU grad
    dconv = drelu * (conv_out > 0)
    # conv grads
    dW_conv = np.zeros_like(W_conv)
    db_conv = np.zeros_like(b_conv)
    for f in range(F):
        db_conv[f] = dconv[:, :, f].sum(axis=0)
        for k in range(K):
            idx = np.arange(d) + k - PAD
            mask = (idx >= 0) & (idx < d)
            if mask.any():
                valid_idx = idx[mask]
                dW_conv[f, k] = np.sum(x[:, valid_idx] * dconv[np.arange(N)[:, None], mask, f])
    return dW_conv, db_conv, dW_dense, db_dense

def train_epoch(X, y, params, opt_state, rng):
    W_conv, b_conv, W_dense, b_dense = params
    m_Wc, v_Wc, m_bc, v_bc, m_Wd, v_Wd, m_bd, v_bd = opt_state
    t = 0
    order = rng.permutation(len(X))
    for s in range(0, len(X), BATCH):
        idx = order[s:s+BATCH]
        xb, yb = X[idx], y[idx]
        logits, pooled, relu_out, conv_out = forward(xb, W_conv, b_conv, W_dense, b_dense)
        dW_conv, db_conv, dW_dense, db_dense = loss_and_grad(logits, yb, pooled, relu_out, conv_out, xb, W_conv, W_dense)
        t += 1
        # Adam updates
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for param, grad, m, v in [
            (W_conv, dW_conv, m_Wc, v_Wc),
            (b_conv, db_conv, m_bc, v_bc),
            (W_dense, dW_dense, m_Wd, v_Wd),
            (b_dense, db_dense, m_bd, v_bd),
        ]:
            m *= beta1; m += (1 - beta1) * grad
            v *= beta2; v += (1 - beta2) * grad * grad
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            param -= LR * m_hat / (np.sqrt(v_hat) + eps)
    return params, (m_Wc, v_Wc, m_bc, v_bc, m_Wd, v_Wd, m_bd, v_bd)

def evaluate(X, y, params):
    W_conv, b_conv, W_dense, b_dense = params
    logits, _, _, _ = forward(X, W_conv, b_conv, W_dense, b_dense)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = len(X_bytes)
    X = decode_bytes(X_bytes)

    # split: last 20% for validation
    val_size = int(N * VALID_FRAC)
    train_size = N - val_size
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:], y[train_size:]

    rng = np.random.default_rng(SEED)
    # Phase 1: train on train split, validate to pick best epoch
    params = init_params(rng, d, C)
    opt_state = tuple(np.zeros_like(p) for p in params for _ in (0,1))  # 8 arrays
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    for epoch in range(1, MAX_EPOCHS + 1):
        params, opt_state = train_epoch(X_train, y_train, params, opt_state, rng)
        val_acc = evaluate(X_val, y_val, params)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        if epoch - best_epoch >= PATIENCE:
            break

    # Phase 2: retrain on all data for best_epoch epochs
    rng = np.random.default_rng(SEED)  # reset seed for identical initialization
    params = init_params(rng, d, C)
    opt_state = tuple(np.zeros_like(p) for p in params for _ in (0,1))
    for epoch in range(best_epoch):
        params, opt_state = train_epoch(X, y, params, opt_state, rng)

    W_conv, b_conv, W_dense, b_dense = params
    # Write weights.bin
    MAGIC = 0x434E4E31  # 'CNN1' big-endian
    header = struct.pack("<5i", MAGIC, d, C, F, K)
    body = (
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_dense.astype("<f4").tobytes() +
        b_dense.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN with global max pooling. Input: 64 bytes per record. Output: 1 byte class. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = 2;
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + F * K;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(F * sizeof(float));
    float *max_vals = malloc(F * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // decode to float [-4,4]
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // initialize max_vals to -inf
        for (int f = 0; f < F; f++) max_vals[f] = -1e30f;

        // convolution + ReLU + max pooling in one pass
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float b = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) sum += xf[idx] * w[kk];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > max_vals[f]) max_vals[f] = relu;
            }
        }

        // dense layer
        float scores[2] = {b_dense[0], b_dense[1]};
        for (int f = 0; f < F; f++) {
            float m = max_vals[f];
            scores[0] += m * W_dense[f * C + 0];
            scores[1] += m * W_dense[f * C + 1];
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(conv_out);
    free(max_vals);
    return 0;
}
```