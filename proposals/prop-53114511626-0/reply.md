```hypothesis
Family: anomcnn (1D CNN with global average pooling for anomaly detection on 64-sample windows).
Why: The anomalies (spikes, level shifts, frequency changes) are local temporal patterns that 1D convolutions can capture efficiently. A small CNN with 8 filters of kernel size 5, followed by global average pooling and a linear layer, has few parameters (~200) and low inference cost (~3k ops). It should beat linear models on accuracy while remaining fast.
Failure signal: If dev accuracy is not above 0.97 (label-linear baseline ~0.9695), the model is not capturing useful patterns.
```

```python
"""anomcnn: 1D CNN for anomaly detection on 64-sample quantized windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single thread, numpy + stdlib only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, padding=2) -> ReLU
-> GlobalAvgPool -> Linear(2) -> softmax. Trained with Adam (lr=1e-3, L2=1e-4)."""
import json, math, struct, sys
from numpy.lib.stride_tricks import as_strided

import numpy as np

SEED = 12345
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
VAL_SPLIT = 0.2  # last 20% in file order

NUM_FILTERS = 8
KERNEL_SIZE = 5
PADDING = (KERNEL_SIZE - 1) // 2  # 2
NUM_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(rng):
    # He initialization for conv and fc
    fan_in_conv = KERNEL_SIZE
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in_conv), (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    fan_in_fc = NUM_FILTERS
    fc_w = (rng.normal(0, math.sqrt(2.0 / fan_in_fc), (NUM_FILTERS, NUM_CLASSES))).astype(np.float32)
    fc_b = np.zeros(NUM_CLASSES, np.float32)
    return conv_w, conv_b, fc_w, fc_b


def forward(x, conv_w, conv_b, fc_w, fc_b):
    # x: (B, 64) normalized float32
    B = x.shape[0]
    # pad
    x_pad = np.pad(x, ((0, 0), (PADDING, PADDING)), mode='constant')
    # windowed view: (B, 64, 5)
    windowed = as_strided(x_pad, shape=(B, 64, KERNEL_SIZE),
                          strides=(x_pad.strides[0], x_pad.strides[1], x_pad.strides[1]))
    # conv: (B, 64, 8)
    conv_out = np.einsum('bpi,fi->bpf', windowed, conv_w) + conv_b
    # ReLU
    conv_out = np.maximum(conv_out, 0, dtype=np.float32)
    # global average pooling: (B, 8)
    pooled = conv_out.mean(axis=1)
    # logits: (B, 2)
    logits = pooled @ fc_w + fc_b
    return logits, pooled, conv_out, windowed


def loss_and_grad(logits, y, pooled, conv_out, windowed, conv_w, fc_w):
    B = logits.shape[0]
    # softmax cross-entropy gradient
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    probs /= B  # (B, 2)
    loss = -np.log(np.maximum(probs[np.arange(B), y] + 1.0, 1e-12)).mean()  # approximate
    # gradients
    grad_fc_w = pooled.T @ probs + L2 * fc_w  # (8, 2)
    grad_fc_b = probs.sum(axis=0)             # (2,)
    grad_pooled = probs @ fc_w.T              # (B, 8)
    # backprop through average pooling
    grad_conv_out = grad_pooled[:, :, None] / 64.0  # (B, 8, 1) -> broadcast to (B, 64, 8)
    # ReLU mask
    grad_conv_out *= (conv_out > 0)
    # backprop through conv
    # grad_conv_w: (8, 5) = sum over batch and positions of windowed * grad_conv_out
    grad_conv_w = np.einsum('bpi,bpf->fi', windowed, grad_conv_out) + L2 * conv_w
    grad_conv_b = grad_conv_out.sum(axis=(0, 1))  # (8,)
    return loss, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b


def evaluate(X, y, conv_w, conv_b, fc_w, fc_b):
    logits, _, _, _ = forward(X, conv_w, conv_b, fc_w, fc_b)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]
    assert N == 4000

    # split: last 20% for validation
    val_start = int(N * (1 - VAL_SPLIT))
    train_idx = np.arange(val_start)
    val_idx = np.arange(val_start, N)

    # compute normalization on training split
    X_train = X[train_idx].astype(np.float32)
    y_train = y[train_idx]
    X_val = X[val_idx].astype(np.float32)
    y_val = y[val_idx]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0

    def normalize(X_raw, mean, std):
        return (X_raw - mean) / std

    X_train_norm = normalize(X_train, mean, std)
    X_val_norm = normalize(X_val, mean, std)

    # first training to find best epoch
    rng = np.random.default_rng(SEED)
    conv_w, conv_b, fc_w, fc_b = init_params(rng)

    # Adam state
    params = [conv_w, conv_b, fc_w, fc_b]
    grads = [np.zeros_like(p) for p in params]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_epoch = 0

    for epoch in range(MAX_EPOCHS):
        perm = rng.permutation(len(train_idx))
        for s in range(0, len(train_idx), BATCH):
            idx = perm[s:s + BATCH]
            xb = X_train_norm[idx]
            yb = y_train[idx]
            logits, pooled, conv_out, windowed = forward(xb, conv_w, conv_b, fc_w, fc_b)
            loss, g_conv_w, g_conv_b, g_fc_w, g_fc_b = loss_and_grad(logits, yb, pooled, conv_out, windowed, conv_w, fc_w)
            grads[0][:] = g_conv_w
            grads[1][:] = g_conv_b
            grads[2][:] = g_fc_w
            grads[3][:] = g_fc_b
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        val_acc = evaluate(X_val_norm, y_val, conv_w, conv_b, fc_w, fc_b)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1

    # retrain on all data for best_epoch epochs
    # recompute normalization on all data
    X_all = X.astype(np.float32)
    y_all = y
    mean_all = X_all.mean(axis=0)
    std_all = X_all.std(axis=0)
    std_all[std_all == 0] = 1.0
    X_all_norm = normalize(X_all, mean_all, std_all)

    # re-initialize with same seed
    rng2 = np.random.default_rng(SEED)
    conv_w, conv_b, fc_w, fc_b = init_params(rng2)
    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(best_epoch):
        perm = rng2.permutation(N)
        for s in range(0, N, BATCH):
            idx = perm[s:s + BATCH]
            xb = X_all_norm[idx]
            yb = y_all[idx]
            logits, pooled, conv_out, windowed = forward(xb, conv_w, conv_b, fc_w, fc_b)
            loss, g_conv_w, g_conv_b, g_fc_w, g_fc_b = loss_and_grad(logits, yb, pooled, conv_out, windowed, conv_w, fc_w)
            grads[0][:] = g_conv_w
            grads[1][:] = g_conv_b
            grads[2][:] = g_fc_w
            grads[3][:] = g_fc_b
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights.bin
    # magic: 0x414E4F4D ('ANOM' in little-endian: M O N A)
    magic = 0x414E4F4D
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, NUM_CLASSES)
    # floats: mean[64], std[64], conv_w[8*5], conv_b[8], fc_w[8*2], fc_b[2]
    float_arrays = [
        mean_all.astype(np.float32),
        std_all.astype(np.float32),
        conv_w.ravel().astype(np.float32),
        conv_b.astype(np.float32),
        fc_w.ravel().astype(np.float32),
        fc_b.astype(np.float32),
    ]
    float_bytes = b"".join(arr.tobytes() for arr in float_arrays)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(float_bytes)


if __name__ == "__main__":
    main()
```

```c
/* anomcnn inference: ./infer weights.bin in.rec N
 * 1D CNN with 8 filters, kernel 5, global average pooling, linear 2-class.
 * Weights format: magic 0x414E4F4D, int32 d, nf, ks, nc; then float32 arrays:
 * mean[d], std[d], conv_w[nf*ks], conv_b[nf], fc_w[nf*nc], fc_b[nc]. */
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
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], nf = hd[2], ks = hd[3], nc = hd[4];
    if (d != 64 || nf != 8 || ks != 5 || nc != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    const int PAD = (ks - 1) / 2;  // 2
    long expected = 20 + 4L * (d + d + nf*ks + nf + nf*nc + nc);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + nf * ks;
    const float *fc_w = conv_b + nf;
    const float *fc_b = fc_w + nf * nc;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float x_norm[64];
    float x_pad[68];
    float conv_out[64][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // pad
        x_pad[0] = x_pad[1] = 0.0f;
        memcpy(x_pad + 2, x_norm, d * sizeof(float));
        x_pad[66] = x_pad[67] = 0.0f;

        // convolution + ReLU
        for (int f = 0; f < nf; f++) {
            const float *w = conv_w + f * ks;
            float b = conv_b[f];
            for (int p = 0; p < d; p++) {
                float sum = b;
                for (int kk = 0; kk < ks; kk++) {
                    sum += x_pad[p + kk] * w[kk];
                }
                conv_out[p][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global average pooling
        for (int f = 0; f < nf; f++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) sum += conv_out[p][f];
            pooled[f] = sum / d;
        }

        // fully connected
        for (int c = 0; c < nc; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < nf; f++) {
                sum += pooled[f] * fc_w[f * nc + c];
            }
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```