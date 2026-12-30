```hypothesis
Family: label-conv1d. A tiny 1D convolutional network (8 filters, kernel 3, global max-pool, linear head) on per-position z-scored bytes. Anomalies (spikes, level shifts, frequency changes) create local deviations that convolutions detect better than a linear model. If dev accuracy does not exceed label-linear by >0.5%, the family is not worthwhile.
```
```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on tuning split conceptually)
NUM_FILTERS = 8
KERNEL_SIZE = 3
PADDING = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
PATIENCE = 5
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / (std + 1e-8)

def conv1d_forward(X, W, b):
    # X: (n, 64), W: (3, F), b: (F,)
    n = X.shape[0]
    X_pad = np.zeros((n, 64 + 2 * PADDING), dtype=np.float32)
    X_pad[:, PADDING:PADDING+64] = X
    windows = np.lib.stride_tricks.sliding_window_view(X_pad, KERNEL_SIZE, axis=1)  # (n, 64, 3)
    Z = np.einsum('nij,jk->nik', windows, W) + b  # (n, 64, F)
    return Z, windows

def relu(x):
    return np.maximum(x, 0)

def max_pool_forward(A):
    # A: (n, 64, F)
    P = np.max(A, axis=1)  # (n, F)
    idx = np.argmax(A, axis=1)  # (n, F)
    return P, idx

def linear_forward(P, W, b):
    return P @ W + b

def softmax_cross_entropy(logits, y):
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1
    grad /= n
    return loss, grad

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_total = X_all.shape[0]
    val_split = int(0.2 * n_total)
    # tuning split is last 20% (file order)
    X_train, X_val = X_all[:-val_split], X_all[-val_split:]
    y_train, y_val = y_all[:-val_split], y_all[-val_split:]

    # compute mean/std on training set only
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    X_train_n = normalize(X_train.astype(np.float32), mean, std)
    X_val_n = normalize(X_val.astype(np.float32), mean, std)

    d = X_train.shape[1]
    F = NUM_FILTERS
    C = card["classes"]

    rng = np.random.default_rng(SEED)
    # init weights
    W1 = (rng.uniform(-1, 1, (KERNEL_SIZE, F)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b1 = np.zeros(F, np.float32)
    W2 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    t = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(X_train_n))
        for s in range(0, len(X_train_n), BATCH):
            idx = order[s:s+BATCH]
            xb = X_train_n[idx]
            yb = y_train[idx]

            # forward
            Z1, windows = conv1d_forward(xb, W1, b1)
            A1 = relu(Z1)
            P1, pool_idx = max_pool_forward(A1)
            logits = linear_forward(P1, W2, b2)

            loss, dlogits = softmax_cross_entropy(logits, yb)

            # backward
            dW2 = P1.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dP1 = dlogits @ W2.T

            # max pool backprop
            dA1 = np.zeros_like(A1)
            n_batch = xb.shape[0]
            for i in range(n_batch):
                for f in range(F):
                    dA1[i, pool_idx[i, f], f] = dP1[i, f]

            # relu backprop
            dZ1 = dA1 * (Z1 > 0)

            # conv backprop
            db1 = dZ1.sum(axis=(0,1))
            dW1 = np.einsum('nij,nik->jk', windows, dZ1) + L2 * W1

            grads = [dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation
        Z1_val, _ = conv1d_forward(X_val_n, W1, b1)
        A1_val = relu(Z1_val)
        P1_val, _ = max_pool_forward(A1_val)
        logits_val = linear_forward(P1_val, W2, b2)
        preds = np.argmax(logits_val, axis=1)
        val_acc = (preds == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        if epoch - best_epoch >= PATIENCE:
            break

    # retrain on all data for best_epoch+1 epochs
    X_all_n = normalize(X_all.astype(np.float32), mean, std)
    # reinitialize with same seed
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (KERNEL_SIZE, F)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b1 = np.zeros(F, np.float32)
    W2 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch + 1):
        order = rng.permutation(len(X_all_n))
        for s in range(0, len(X_all_n), BATCH):
            idx = order[s:s+BATCH]
            xb = X_all_n[idx]
            yb = y_all[idx]
            Z1, windows = conv1d_forward(xb, W1, b1)
            A1 = relu(Z1)
            P1, _ = max_pool_forward(A1)
            logits = linear_forward(P1, W2, b2)
            loss, dlogits = softmax_cross_entropy(logits, yb)
            dW2 = P1.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dP1 = dlogits @ W2.T
            dA1 = np.zeros_like(A1)
            n_batch = xb.shape[0]
            pool_idx = np.argmax(A1, axis=1)
            for i in range(n_batch):
                for f in range(F):
                    dA1[i, pool_idx[i, f], f] = dP1[i, f]
            dZ1 = dA1 * (Z1 > 0)
            db1 = dZ1.sum(axis=(0,1))
            dW1 = np.einsum('nij,nik->jk', windows, dZ1) + L2 * W1
            grads = [dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    W1, b1, W2, b2 = params

    # write weights
    magic = 0x564E4F43  # 'CONV' little-endian
    out = struct.pack("<5i", magic, d, F, KERNEL_SIZE, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 20 || hd[0] != 0x564E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || C != 2 || F != 8) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    size_t expected = 20 + (size_t)d*4*2 + (size_t)F*K*4 + (size_t)F*4 + (size_t)F*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std = mean + d;
    const float *W1 = std + d;
    const float *b1 = W1 + F * K;
    const float *W2 = b1 + F;
    const float *b2 = W2 + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inp = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            inp[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding 1 (zero padding)
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = b1[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // padding 1
                    float val = (idx >= 0 && idx < d) ? inp[idx] : 0.0f;
                    sum += val * W1[kk * F + f];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * W2[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```