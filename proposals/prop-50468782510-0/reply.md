```hypothesis
Family: label-cnn1d. A tiny 1D CNN (16 filters, kernel 3, ReLU, global max-pool, linear) exploits local temporal structure of spikes, level shifts, and frequency changes in 64-sample quantized sinusoids. It should surpass label-linear (logistic regression) on dev accuracy while adding only ~3k multiply-adds per item. If dev accuracy does not exceed label-linear by ≥0.5%, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly detection).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(16, kernel=3, valid) -> ReLU -> GlobalMaxPool -> Dense(2).
Hyperparameters tuned on last 20% of train.in (validation), then retrained on all train.in.
Exported weights: magic 0x434E4E31, int32 L, C_in, C_out, K, C; float32 mean[L], std[L], W_conv[C_out][K], b_conv[C_out], W_dense[C][C_out], b_dense[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
EPOCHS = 50
LR_GRID = [1e-3, 3e-3]
FILTER_GRID = [8, 16]
KERNEL = 3
VAL_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sliding_window_view(x, window_shape, axis=1):
    """numpy.lib.stride_tricks.sliding_window_view for 3D (N, L, 1) -> (N, L-K+1, K)."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    return swv(x, window_shape=window_shape, axis=axis)

def init_params(L, C_out, K, C, rng):
    # He init for conv, Xavier for dense
    W_conv = rng.normal(0, math.sqrt(2.0 / K), size=(C_out, K)).astype(np.float32)
    b_conv = np.zeros(C_out, np.float32)
    W_dense = rng.normal(0, math.sqrt(2.0 / C_out), size=(C, C_out)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)
    return W_conv, b_conv, W_dense, b_dense

def forward(X, mean, std, W_conv, b_conv, W_dense, b_dense, training=False):
    # X: (N, L) uint8
    Xn = (X.astype(np.float32) - mean) / std          # (N, L)
    Xn = Xn[:, :, np.newaxis]                         # (N, L, 1)
    windows = sliding_window_view(Xn, (KERNEL,), axis=1)  # (N, Lout, K)
    Lout = windows.shape[1]
    conv = np.einsum('nlk,ck->nlc', windows, W_conv) + b_conv  # (N, Lout, C_out)
    relu = np.maximum(conv, 0)
    if training:
        max_idx = np.argmax(relu, axis=1)             # (N, C_out)
        pool = relu[np.arange(relu.shape[0])[:, None], max_idx, np.arange(relu.shape[2])]
        return pool, max_idx, windows, relu
    else:
        pool = np.max(relu, axis=1)                   # (N, C_out)
    logits = pool @ W_dense.T + b_dense               # (N, C)
    return logits, None, None, None

def loss_and_grad(logits, y, pool, max_idx, windows, relu, W_dense, C_out, C):
    N = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    dlogits = probs
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    # dense grad
    dW_dense = dlogits.T @ pool
    db_dense = dlogits.sum(axis=0)
    dpool = dlogits @ W_dense                         # (N, C_out)
    # maxpool grad
    drelu = np.zeros_like(relu)
    drelu[np.arange(N)[:, None], max_idx, np.arange(C_out)] = dpool
    # relu grad
    drelu *= (relu > 0)
    # conv grad
    dW_conv = np.einsum('nlk,nlc->ck', windows, drelu)
    db_conv = drelu.sum(axis=(0,1))
    return loss, dW_conv, db_conv, dW_dense, db_dense

def adam_step(params, grads, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m[i] = beta1 * m[i] + (1 - beta1) * g
        v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
        m_hat = m[i] / (1 - beta1 ** t)
        v_hat = v[i] / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def train_model(X, y, mean, std, lr, C_out, rng, epochs=EPOCHS):
    N, L = X.shape
    C = 2
    W_conv, b_conv, W_dense, b_dense = init_params(L, C_out, KERNEL, C, rng)
    params = [W_conv, b_conv, W_dense, b_dense]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    order = np.arange(N)
    for _ in range(epochs):
        rng.shuffle(order)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            pool, max_idx, windows, relu = forward(Xb, mean, std, W_conv, b_conv, W_dense, b_dense, training=True)
            loss, dW_conv, db_conv, dW_dense, db_dense = loss_and_grad(
                None, yb, pool, max_idx, windows, relu, W_dense, C_out, C)
            t += 1
            adam_step(params, [dW_conv, db_conv, dW_dense, db_dense], m, v, t, lr)
    return W_conv, b_conv, W_dense, b_dense

def evaluate(X, y, mean, std, W_conv, b_conv, W_dense, b_dense):
    logits, _, _, _ = forward(X, mean, std, W_conv, b_conv, W_dense, b_dense)
    pred = np.argmax(logits, axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    L = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, L)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]
    val_size = int(N * VAL_FRAC)
    train_idx = np.arange(N - val_size)
    val_idx = np.arange(N - val_size, N)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    # per-position normalization on training set
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    # hyperparameter search on validation
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    for lr in LR_GRID:
        for C_out in FILTER_GRID:
            rng_search = np.random.default_rng(SEED)  # same init each config
            W_conv, b_conv, W_dense, b_dense = train_model(X_train, y_train, mean, std, lr, C_out, rng_search)
            acc = evaluate(X_val, y_val, mean, std, W_conv, b_conv, W_dense, b_dense)
            if acc > best_acc:
                best_acc = acc
                best_params = (lr, C_out, W_conv, b_conv, W_dense, b_dense)
    # retrain on full data with best hyperparameters
    lr, C_out, _, _, _, _ = best_params
    rng_final = np.random.default_rng(SEED)
    W_conv, b_conv, W_dense, b_dense = train_model(X, y, mean, std, lr, C_out, rng_final)
    # write weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, L, 1, C_out, KERNEL, C)
    body = (mean.tobytes() + std.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_dense.astype("<f4").tobytes() + b_dense.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer.c: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434E4E31, int32 L, C_in, C_out, K, C;
 * float32 mean[L], std[L], W_conv[C_out][K], b_conv[C_out], W_dense[C][C_out], b_dense[C]. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int L = hd[1], C_in = hd[2], C_out = hd[3], K = hd[4], C = hd[5];
    if (C_in != 1 || C != 2 || K != 3 || L != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 24
        + (size_t)L * 2 * sizeof(float)          // mean, std
        + (size_t)C_out * K * sizeof(float)      // W_conv
        + (size_t)C_out * sizeof(float)          // b_conv
        + (size_t)C * C_out * sizeof(float)      // W_dense
        + (size_t)C * sizeof(float);             // b_dense
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }
    const float *mean = (const float *)(hd + 6);
    const float *std  = mean + L;
    const float *W_conv = std + L;
    const float *b_conv = W_conv + (size_t)C_out * K;
    const float *W_dense = b_conv + C_out;
    const float *b_dense = W_dense + (size_t)C * C_out;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(L * sizeof(float));
    float *conv_out = malloc((L - K + 1) * C_out * sizeof(float));
    float *pool_out = malloc(C_out * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }
        // normalize
        for (int j = 0; j < L; j++) xn[j] = (xi[j] - mean[j]) / std[j];
        // conv1d + ReLU
        int Lout = L - K + 1;
        for (int c = 0; c < C_out; c++) {
            const float *wc = W_conv + c * K;
            float bc = b_conv[c];
            for (int t = 0; t < Lout; t++) {
                float sum = bc;
                for (int kk = 0; kk < K; kk++) sum += xn[t + kk] * wc[kk];
                conv_out[t * C_out + c] = sum > 0 ? sum : 0;
            }
        }
        // global max pool
        for (int c = 0; c < C_out; c++) {
            float mx = -1e30f;
            for (int t = 0; t < Lout; t++) {
                float v = conv_out[t * C_out + c];
                if (v > mx) mx = v;
            }
            pool_out[c] = mx;
        }
        // dense
        float scores[2];
        for (int cl = 0; cl < C; cl++) {
            const float *wd = W_dense + cl * C_out;
            float s = b_dense[cl];
            for (int c = 0; c < C_out; c++) s += pool_out[c] * wd[c];
            scores[cl] = s;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```