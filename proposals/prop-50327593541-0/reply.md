```hypothesis
Family: label-cnn1d. A 1D CNN with global average pooling captures local temporal patterns (spikes, frequency shifts) better than a linear model. The small kernel size (3-5) and few filters (8-32) keep inference fast. If dev accuracy does not exceed label-linear by >0.5%, the model is too complex for this data.
```

```python
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

GRID = [
    {"F": 8, "K": 3, "lr": 3e-3, "l2": 1e-4},
    {"F": 16, "K": 3, "lr": 3e-3, "l2": 1e-4},
    {"F": 16, "K": 5, "lr": 3e-3, "l2": 1e-4},
    {"F": 32, "K": 5, "lr": 1e-3, "l2": 1e-4},
]
SEED = 1
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000
MAGIC = 0x434E4E31  # "CNN1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X.astype(np.float32) - mean) / std

def conv_forward(x, W, b):
    # x: (B, 64), W: (F, K), b: (F)
    B, L = x.shape
    F, K = W.shape
    pad = (K - 1) // 2
    x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')
    windows = sliding_window_view(x_pad, K, axis=1)  # (B, 64, K)
    out = np.einsum('bik,fk->bfi', windows, W) + b[:, None]
    return out  # (B, F, 64)

def train_loop(X, y, hp, epochs, rng, mean, std):
    X_n = normalize(X, mean, std)
    F, K = hp["F"], hp["K"]
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.uniform(-1, 1, (F, 2)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(2, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_n.shape[0]
    pad = (K - 1) // 2
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_n[idx]
            yy = y[idx]
            B = x.shape[0]
            # forward
            x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')
            windows = sliding_window_view(x_pad, K, axis=1)  # (B, 64, K)
            conv = np.einsum('bik,fk->bfi', windows, W_conv) + b_conv[:, None]
            relu = np.maximum(conv, 0)
            pool = relu.mean(axis=2)  # (B, F)
            logits = pool @ W_lin + b_lin
            # loss
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # backward
            dlogits = probs
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B
            # linear grads
            dW_lin = pool.T @ dlogits + 2 * hp["l2"] * W_lin
            db_lin = dlogits.sum(axis=0)
            # pool grad
            dpool = dlogits @ W_lin.T  # (B, F)
            # relu grad
            drelu = (dpool[:, :, None] / 64.0) * (relu > 0)
            # conv grads
            dW_conv = np.einsum('bik,bfi->fk', windows, drelu) + 2 * hp["l2"] * W_conv
            db_conv = drelu.sum(axis=(0, 2))
            grads = [dW_conv, db_conv, dW_lin, db_lin]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= hp["lr"] * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def evaluate(X, y, hp, params, mean, std):
    X_n = normalize(X, mean, std)
    W_conv, b_conv, W_lin, b_lin = params
    F, K = hp["F"], hp["K"]
    pad = (K - 1) // 2
    x_pad = np.pad(X_n, ((0,0), (pad, pad)), mode='constant')
    windows = sliding_window_view(x_pad, K, axis=1)
    conv = np.einsum('bik,fk->bfi', windows, W_conv) + b_conv[:, None]
    relu = np.maximum(conv, 0)
    pool = relu.mean(axis=2)
    logits = pool @ W_lin + b_lin
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]
    split = n_all - n_all // 5  # last 20% for tuning
    X_train, X_val = X_all[:split], X_all[split:]
    y_train, y_val = y_all[:split], y_all[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_hp = None
    best_params = None
    best_mean = best_std = None

    for hp in GRID:
        mean = X_train.mean(axis=0).astype(np.float32)
        std = X_train.std(axis=0).astype(np.float32)
        std[std == 0] = 1.0
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
        params = train_loop(X_train, y_train, hp, epochs, rng, mean, std)
        acc = evaluate(X_val, y_val, hp, params, mean, std)
        if acc > best_acc:
            best_acc = acc
            best_hp = hp
            best_params = params
            best_mean, best_std = mean, std

    # retrain on all data
    mean_all = X_all.mean(axis=0).astype(np.float32)
    std_all = X_all.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_all))
    final_params = train_loop(X_all, y_all, best_hp, epochs, rng, mean_all, std_all)
    W_conv, b_conv, W_lin, b_lin = final_params
    F, K = best_hp["F"], best_hp["K"]
    d = card["input"]["bytes"]
    # pack weights
    # magic, d, F, K
    header = struct.pack("<4i", MAGIC, d, F, K)
    body = (
        mean_all.astype("<f4").tobytes() +
        std_all.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3];
    if (d != 64 || F < 1 || F > 128 || K < 1 || K > 7 || K % 2 == 0) {
        fprintf(stderr, "bad header values\n"); return 3;
    }
    int pad = (K - 1) / 2;
    long expected = 16L + 4L * (2L * d + (long)F * K + F + (long)F * 2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *W_conv = ptr; ptr += (long)F * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_lin = ptr; ptr += (long)F * 2;
    const float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc((long)F * d * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(2 * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // convolution
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * W_conv[(long)f * K + kk];
                }
                conv_out[(long)f * d + t] = sum;
            }
        }
        // ReLU and global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[(long)f * d + t];
                sum += (v > 0.0f) ? v : 0.0f;
            }
            pool_out[f] = sum / d;
        }
        // linear
        logits[0] = b_lin[0];
        logits[1] = b_lin[1];
        for (int f = 0; f < F; f++) {
            logits[0] += pool_out[f] * W_lin[(long)f * 2 + 0];
            logits[1] += pool_out[f] * W_lin[(long)f * 2 + 1];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```