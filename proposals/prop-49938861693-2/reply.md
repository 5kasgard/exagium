```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 3, global average pooling, linear head) captures local temporal patterns (spikes, level shifts, frequency changes) better than a linear model on raw bytes. With only ~50 float32 weights it stays extremely lightweight. We expect higher dev accuracy than label-linear at similar or lower CPU cost. If dev accuracy does not improve by at least 0.5% absolute, the hypothesis fails.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000
NUM_FILTERS = 8
KERNEL_SIZE = 3
VAL_FRACTION = 0.2  # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize to [-1, 1] float32
    X = (X.astype(np.float32) - 127.5) / 127.5

    # Split: last 20% for validation (card's tuning split)
    val_size = int(n * VAL_FRACTION)
    train_size = n - val_size
    idx = np.arange(n)
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:], y[train_size:]

    rng = np.random.default_rng(SEED)

    # He initialization for ReLU
    conv_w = rng.normal(0, np.sqrt(2.0 / KERNEL_SIZE), size=(NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    fc_w = rng.normal(0, np.sqrt(2.0 / NUM_FILTERS), size=(NUM_FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(Xb):
        """Return logits, and cache for backward."""
        B = Xb.shape[0]
        # Pad: (B, d+2)
        X_pad = np.pad(Xb, ((0,0),(1,1)), mode='constant')
        # Convolution: (B, F, d)
        conv = np.empty((B, NUM_FILTERS, d), dtype=np.float32)
        for f in range(NUM_FILTERS):
            w = conv_w[f]
            conv[:, f, :] = (X_pad[:, 0:d] * w[0] +
                             X_pad[:, 1:d+1] * w[1] +
                             X_pad[:, 2:d+2] * w[2] +
                             conv_b[f])
        relu = np.maximum(conv, 0)
        avg = relu.mean(axis=2)                     # (B, F)
        logits = avg @ fc_w + fc_b                  # (B, C)
        cache = (Xb, X_pad, conv, relu, avg)
        return logits, cache

    def loss_and_grad(logits, yb, cache):
        B = yb.shape[0]
        # Softmax cross-entropy gradient
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        dlogits = probs / B                         # (B, C)

        # Gradients for fc
        _, _, _, _, avg = cache
        dfc_w = avg.T @ dlogits                     # (F, C)
        dfc_b = dlogits.sum(axis=0)                 # (C)

        # Backprop through avg pooling and ReLU
        davg = dlogits @ fc_w.T                     # (B, F)
        drelu = davg[:, :, None] / d                # (B, F, d)
        Xb, X_pad, conv, relu, _ = cache
        drelu *= (conv > 0)

        # Gradients for conv
        dconv_w = np.zeros_like(conv_w)
        dconv_b = np.zeros_like(conv_b)
        for f in range(NUM_FILTERS):
            df = drelu[:, f, :]                     # (B, d)
            dconv_b[f] = df.sum()
            dconv_w[f, 0] = (X_pad[:, 0:d] * df).sum()
            dconv_w[f, 1] = (X_pad[:, 1:d+1] * df).sum()
            dconv_w[f, 2] = (X_pad[:, 2:d+2] * df).sum()

        grads = [dconv_w, dconv_b, dfc_w, dfc_b]
        # L2 regularization
        for i, p in enumerate(params):
            grads[i] += L2 * p
        return grads

    def evaluate(Xe, ye):
        logits, _ = forward(Xe)
        preds = logits.argmax(axis=1)
        return (preds == ye).mean()

    # Train on train split with validation to pick best epoch
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    n_train = X_train.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))

    for epoch in range(epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            logits, cache = forward(Xb)
            grads = loss_and_grad(logits, yb, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]

    # Retrain on all data for best_epoch epochs
    if best_params is not None:
        params = best_params
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        for epoch in range(best_epoch):
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s+BATCH]
                Xb, yb = X[idx], y[idx]
                logits, cache = forward(Xb)
                grads = loss_and_grad(logits, yb, cache)
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m[i] *= 0.9; m[i] += 0.1 * gr
                    v[i] *= 0.999; v[i] += 0.001 * gr * gr
                    m_hat = m[i] / (1 - 0.9 ** t)
                    v_hat = v[i] / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    conv_w, conv_b, fc_w, fc_b = params

    # Write weights.bin
    MAGIC = 0x314E4E43  # 'CNN1' little-endian
    header = struct.pack("<5i", MAGIC, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* 1D CNN inference for anomaly detection: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *avg = (float *)malloc(sizeof(float) * F);
    float *logits = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Normalize to [-1, 1] */
        float in[64];
        for (int j = 0; j < d; j++) in[j] = (xi[j] - 127.5f) / 127.5f;

        /* Convolution + ReLU + accumulate for average pooling */
        for (int f = 0; f < F; f++) avg[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                /* kernel indices: j-1, j, j+1 with zero padding */
                if (j > 0)     sum += in[j-1] * conv_w[f * K + 0];
                sum += in[j] * conv_w[f * K + 1];
                if (j < d - 1) sum += in[j+1] * conv_w[f * K + 2];
                if (sum > 0.0f) avg[f] += sum;
            }
        }
        for (int f = 0; f < F; f++) avg[f] /= d;

        /* Linear layer */
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < F; f++) s += avg[f] * fc_w[f * C + c];
            logits[c] = s;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```