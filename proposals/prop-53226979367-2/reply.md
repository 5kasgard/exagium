```hypothesis
Family: label-conv1d. A tiny 1D CNN (one conv layer, global average pooling, linear head) captures local temporal patterns (spike, level shift, frequency change) better than per-sample linear embeddings. It uses far fewer parameters than label-linear, so inference is faster. If dev accuracy does not exceed label-linear by >0.5%, the hypothesis fails.
```
```python
"""label-conv1d: tiny 1D CNN for fixed-size ordinal byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score normalization -> Conv1D (F filters, kernel K, padding=same) -> ReLU
-> GlobalAveragePooling -> Linear(C) -> logits. Trained with Adam on train split, hyperparameters
(F, K, lr, epochs) chosen on last 20% tuning split, then retrained on all train. Deterministic."""
import json, math, struct, sys

import numpy as np

# hyperparameter grid (searched on tuning split)
F_CHOICES = [4, 8, 16]
K_CHOICES = [3, 5, 7]
LR_CHOICES = [1e-2, 3e-3, 1e-3]
SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
L2 = 1e-4
TUNE_FRAC = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, std):
    return (X - mean) / (std + 1e-8)


def conv1d_forward(x, W, b):
    # x: (n, d), W: (F, K), b: (F,) -> (n, d, F)
    n, d = x.shape
    F, K = W.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    out = np.zeros((n, d, F), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            out[:, :, f] += xp[:, k:k + d] * W[f, k]
        out[:, :, f] += b[f]
    return np.maximum(out, 0)  # ReLU


def global_avg_pool(x):
    # x: (n, d, F) -> (n, F)
    return x.mean(axis=1)


def linear_forward(x, W, b):
    return x @ W.T + b


def softmax_cross_entropy_grad(logits, y):
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def train_model(X, y, X_val, y_val, F, K, lr, epochs, rng):
    n, d = X.shape
    C = 2
    # init
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_fc = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val = -1.0
    best_params = None
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            h = conv1d_forward(xb, W_conv, b_conv)          # (b, d, F)
            p = global_avg_pool(h)                          # (b, F)
            logits = linear_forward(p, W_fc, b_fc)          # (b, C)
            # grad
            g = softmax_cross_entropy_grad(logits, yb)      # (b, C)
            # fc grad
            grad_W_fc = g.T @ p + L2 * W_fc
            grad_b_fc = g.sum(0)
            # pool grad
            gp = g @ W_fc                                   # (b, F)
            gp = gp[:, None, :] / X.shape[1]                # (b, 1, F)
            # conv grad (ReLU)
            gh = gp * (h > 0)                               # (b, d, F)
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            pad = K // 2
            xb_pad = np.pad(xb, ((0, 0), (pad, pad)), mode='constant')
            for f in range(F):
                for k in range(K):
                    grad_W_conv[f, k] = (xb_pad[:, k:k + X.shape[1]] * gh[:, :, f]).sum(0)
                grad_b_conv[f] = gh[:, :, f].sum(0)
            grad_W_conv += L2 * W_conv
            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (par, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                par -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        # validation
        h_val = conv1d_forward(X_val, W_conv, b_conv)
        p_val = global_avg_pool(h_val)
        logits_val = linear_forward(p_val, W_fc, b_fc)
        val_acc = accuracy(logits_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_val, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = len(X)
    rng = np.random.default_rng(SEED)

    # per-position normalization stats on full train (will recompute after split)
    # split
    tune_size = int(n * TUNE_FRAC)
    train_size = n - tune_size
    idx = np.arange(n)
    rng.shuffle(idx)
    train_idx, tune_idx = idx[:train_size], idx[train_size:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # compute normalization on training split only
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    X_train_n = normalize(X_train.astype(np.float32), mean, std)
    X_tune_n = normalize(X_tune.astype(np.float32), mean, std)

    # grid search
    best_score = -1
    best_hp = None
    best_params = None
    for F in F_CHOICES:
        for K in K_CHOICES:
            for lr in LR_CHOICES:
                epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / train_size))
                val_acc, params = train_model(X_train_n, y_train, X_tune_n, y_tune, F, K, lr, epochs, rng)
                if val_acc > best_score:
                    best_score = val_acc
                    best_hp = (F, K, lr, epochs)
                    best_params = params
    print(f"Best hyperparams: F={best_hp[0]}, K={best_hp[1]}, lr={best_hp[2]}, epochs={best_hp[3]}, val_acc={best_score:.4f}")

    # retrain on all train
    mean_full = X.mean(axis=0).astype(np.float32)
    std_full = X.std(axis=0).astype(np.float32)
    X_full_n = normalize(X.astype(np.float32), mean_full, std_full)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    F, K, lr, _ = best_hp
    _, final_params = train_model(X_full_n, y, X_full_n, y, F, K, lr, epochs_full, rng)
    W_conv, b_conv, W_fc, b_fc = final_params

    # save weights
    # magic: 0x434F4E56 ("CONV")
    # int32: d, F, K, C
    # float32: mean[d], std[d], W_conv[F][K], b_conv[F], W_fc[C][F], b_fc[C]
    header = struct.pack("<5i", 0x434F4E56, d, F, K, C)
    body = (mean_full.tobytes() + std_full.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class (0 or 1). */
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d <= 0 || F <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + (long)d * 2 * 4 + (long)F * K * 4 + (long)F * 4 + (long)C * F * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    float *mean = (float *)(hd + 5);
    float *std = mean + d;
    float *W_conv = std + d;
    float *b_conv = W_conv + (long)F * K;
    float *W_fc = b_conv + F;
    float *b_fc = W_fc + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((size_t)d * F * sizeof(float));
    float *pool = malloc((size_t)F * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));
    int pad = K / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* normalize */
        float xn[64];  /* max d=64 */
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / (std[j] + 1e-8f);
        }
        /* conv1d + ReLU */
        for (int f = 0; f < F; f++) {
            float bias = b_conv[f];
            const float *wf = W_conv + (long)f * K;
            for (int j = 0; j < d; j++) {
                float acc = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < d) acc += xn[idx] * wf[kk];
                }
                conv_out[(long)j * F + f] = acc > 0 ? acc : 0;
            }
        }
        /* global average pooling */
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[(long)j * F + f];
            pool[f] = sum / d;
        }
        /* linear */
        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            const float *wc = W_fc + (long)c * F;
            for (int f = 0; f < F; f++) acc += pool[f] * wc[f];
            logits[c] = acc;
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```