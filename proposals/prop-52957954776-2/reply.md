```hypothesis
Family "anocnn": a tiny 1D CNN with 8 filters of kernel size 3, global average pooling, and a linear head. It exploits local temporal patterns (spikes, frequency shifts) that the linear model misses. With ~178 parameters it should exceed linear's 0.9695 accuracy at similar or lower inference cost. Failure would be dev accuracy ≤ 0.9695 or instructions per item > 20000.
```

```python
import json, math, struct, sys

import numpy as np

# Architecture hyperparameters
F = 8          # number of filters
K = 3          # kernel size
C = 2          # classes (from card)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)  # last 20% for validation
    rng = np.random.default_rng(SEED)

    # Per-position normalization on training split
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    def normalize(X):
        return ((X.astype(np.float32) - mean) / std).astype(np.float32)
    X_train_n = normalize(X_train)
    X_val_n = normalize(X_val)

    # Initialize parameters
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # conv with padding=1
        x_pad = np.pad(x, ((0,0), (1,1)), mode='constant')  # (B, d+2)
        conv_out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            w = conv_w[f]
            conv_out[:, :, f] = (x_pad[:, 0:d] * w[0] +
                                 x_pad[:, 1:d+1] * w[1] +
                                 x_pad[:, 2:d+2] * w[2]) + conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global average pooling
        pool = conv_out.mean(axis=1)  # (B, F)
        # linear
        logits = pool @ fc_w + fc_b  # (B, C)
        return logits, pool, conv_out

    def loss_and_grad(logits, y_batch):
        B = logits.shape[0]
        # softmax cross-entropy
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        dlogits = probs / B  # (B, C)
        # gradients
        # fc
        grad_fc_w = pool.T @ dlogits + L2 * fc_w
        grad_fc_b = dlogits.sum(axis=0)
        # pool
        dpool = dlogits @ fc_w.T  # (B, F)
        # conv_out (after ReLU)
        dconv = dpool[:, None, :] / d  # (B, 1, F) broadcast
        dconv *= (conv_out > 0)  # ReLU mask
        # conv_w, conv_b
        grad_conv_b = dconv.sum(axis=(0,1))
        grad_conv_w = np.zeros_like(conv_w)
        x_pad = np.pad(x_batch, ((0,0), (1,1)), mode='constant')
        for f in range(F):
            for k in range(K):
                grad_conv_w[f, k] = (x_pad[:, k:k+d] * dconv[:, :, f]).sum()
        grad_conv_w += L2 * conv_w
        return grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b

    # Training on train split with early stopping
    best_val_acc = -1
    best_epoch = 0
    best_params = None
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_train_n[idx]
            y_batch = y_train[idx]
            logits, pool, conv_out = forward(x_batch)
            grads = loss_and_grad(logits, y_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        logits_val, _, _ = forward(X_val_n)
        preds = logits_val.argmax(axis=1)
        val_acc = (preds == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break

    # Retrain on full data for best_epoch epochs
    X_full_n = normalize(X)
    # reinitialize with same seed
    rng = np.random.default_rng(SEED)
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_full_n[idx]
            y_batch = y[idx]
            logits, pool, conv_out = forward(x_batch)
            grads = loss_and_grad(logits, y_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x414E4F43  # "ANOC"
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anocnn inference: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *conv_w = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *fc_w = ptr; ptr += F * C;
    const float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float conv_out[64][8];
    float pool[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // padding=1
                    if (idx >= 0 && idx < d) sum += norm[idx] * w[kk];
                }
                conv_out[t][f] = sum > 0 ? sum : 0;
            }
        }
        // global average pooling
        for (int f = 0; f < F; f++) {
            float s = 0;
            for (int t = 0; t < d; t++) s += conv_out[t][f];
            pool[f] = s / d;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < F; f++) s += pool[f] * fc_w[f * C + c];
            scores[c] = s;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```