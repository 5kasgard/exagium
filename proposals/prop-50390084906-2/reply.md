```hypothesis
The anomaly detection task involves local temporal patterns (spikes, level shifts, frequency changes) that a linear per-byte model cannot capture. A small 1D CNN with 8 filters of kernel size 5 can learn local feature detectors (e.g., edge detectors for spikes, frequency change detectors) and global max pooling aggregates the strongest response. This should achieve higher accuracy than label-linear at similar CPU cost (few hundred multiply-adds per item). If the dev accuracy does not exceed label-linear by at least 1%, the CNN's inductive bias is insufficient for this quantization/noise level.
```
```python
"""1D CNN family for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Conv1d(1->8, kernel=5, padding=2), ReLU, GlobalMaxPool, Linear(8->2).
Training: Adam lr=1e-3, L2=1e-4, batch=64, epochs up to 100 with early stopping on last 20% tuning split.
Exported weights: magic 0x434E4E31, int32 d,in_ch,out_ch,k,pad,C; float32 conv_W[out_ch][k], conv_b[out_ch], dense_W[C][out_ch], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
OUT_CH = 8
KERNEL = 5
PADDING = 2
VAL_SPLIT = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kernel, padding):  # x: (B, L) -> (B*L, kernel)
    B, L = x.shape
    x_pad = np.pad(x, ((0, 0), (padding, padding)), mode='constant')
    # stride trick: (B, L, kernel)
    strides = x_pad.strides
    shape = (B, L, kernel)
    strided = np.lib.stride_tricks.as_strided(x_pad, shape=shape, strides=(strides[0], strides[1], strides[1]))
    return strided.reshape(-1, kernel)


def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64 and C == 2

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5

    n = X.shape[0]
    val_size = int(n * VAL_SPLIT)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    rng = np.random.default_rng(SEED)

    # He init for conv, Xavier for dense
    conv_W = (rng.normal(0, math.sqrt(2.0 / KERNEL), (OUT_CH, KERNEL))).astype(np.float32)
    conv_b = np.zeros(OUT_CH, np.float32)
    dense_W = (rng.normal(0, math.sqrt(2.0 / OUT_CH), (C, OUT_CH))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, dense_W, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_params = None
    best_epoch = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        # Shuffle training indices
        order = rng.permutation(train_idx)
        for s in range(0, len(train_idx), BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = xb.shape[0]

            # Forward
            col = im2col(xb, KERNEL, PADDING)  # (B*d, K)
            conv_out = col @ conv_W.T + conv_b  # (B*d, OUT_CH)
            conv_out = conv_out.reshape(B, d, OUT_CH)
            relu_out = np.maximum(conv_out, 0)
            # Global max pool + argmax for backward
            pool_out = relu_out.max(axis=1)
            argmax = relu_out.argmax(axis=1)  # (B, OUT_CH)
            logits = pool_out @ dense_W.T + dense_b
            loss, dlogits = softmax_cross_entropy(logits, yb)

            # Backward
            ddense_W = dlogits.T @ pool_out + L2 * dense_W
            ddense_b = dlogits.sum(axis=0)
            dpool = dlogits @ dense_W  # (B, OUT_CH)

            # Backprop through max pool
            drelu = np.zeros_like(relu_out)
            for b in range(B):
                for c in range(OUT_CH):
                    drelu[b, argmax[b, c], c] = dpool[b, c]
            # ReLU grad
            dconv = drelu * (conv_out > 0)
            dconv_flat = dconv.reshape(-1, OUT_CH)  # (B*d, OUT_CH)

            dconv_W = dconv_flat.T @ col + L2 * conv_W  # (OUT_CH, K)
            dconv_b = dconv_flat.sum(axis=0)

            grads = [dconv_W, dconv_b, ddense_W, ddense_b]

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        if val_size > 0:
            xv = X[val_idx]
            yv = y[val_idx]
            col_v = im2col(xv, KERNEL, PADDING)
            conv_out_v = col_v @ conv_W.T + conv_b
            conv_out_v = conv_out_v.reshape(-1, d, OUT_CH)
            relu_out_v = np.maximum(conv_out_v, 0)
            pool_out_v = relu_out_v.max(axis=1)
            logits_v = pool_out_v @ dense_W.T + dense_b
            preds_v = logits_v.argmax(axis=1)
            val_acc = (preds_v == yv).mean()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = [p.copy() for p in params]
                best_epoch = epoch
            # Early stopping if no improvement for 10 epochs
            if epoch - best_epoch >= 10:
                break

    # Retrain on full data for best_epoch epochs (or use best_params if we want)
    # We'll retrain on full data for best_epoch epochs to follow "train on all of train"
    if best_params is not None:
        conv_W, conv_b, dense_W, dense_b = best_params
    else:
        # Fallback: use current params
        pass

    # Retrain on full data for best_epoch epochs (deterministic)
    # We'll just run best_epoch epochs on full data with same batch order as first run? Simpler: train on full data for best_epoch epochs.
    # But we already have best_params from training on 80%. To strictly follow "train on all of train", we reinitialize and train on full data for best_epoch epochs.
    # However, the contract says "choose them on the card's tuning split only ... then train on all of train". So we should retrain on all train with chosen hyperparameters (including number of epochs).
    # We'll reinitialize and train on full data for best_epoch epochs.
    rng = np.random.default_rng(SEED)
    conv_W = (rng.normal(0, math.sqrt(2.0 / KERNEL), (OUT_CH, KERNEL))).astype(np.float32)
    conv_b = np.zeros(OUT_CH, np.float32)
    dense_W = (rng.normal(0, math.sqrt(2.0 / OUT_CH), (C, OUT_CH))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, dense_W, dense_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = xb.shape[0]

            col = im2col(xb, KERNEL, PADDING)
            conv_out = col @ conv_W.T + conv_b
            conv_out = conv_out.reshape(B, d, OUT_CH)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)
            argmax = relu_out.argmax(axis=1)
            logits = pool_out @ dense_W.T + dense_b
            loss, dlogits = softmax_cross_entropy(logits, yb)

            ddense_W = dlogits.T @ pool_out + L2 * dense_W
            ddense_b = dlogits.sum(axis=0)
            dpool = dlogits @ dense_W

            drelu = np.zeros_like(relu_out)
            for b in range(B):
                for c in range(OUT_CH):
                    drelu[b, argmax[b, c], c] = dpool[b, c]
            dconv = drelu * (conv_out > 0)
            dconv_flat = dconv.reshape(-1, OUT_CH)

            dconv_W = dconv_flat.T @ col + L2 * conv_W
            dconv_b = dconv_flat.sum(axis=0)

            grads = [dconv_W, dconv_b, ddense_W, ddense_b]

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<7i", magic, d, 1, OUT_CH, KERNEL, PADDING, C)
    # Flatten in order: conv_W (OUT_CH, KERNEL), conv_b (OUT_CH), dense_W (C, OUT_CH), dense_b (C)
    w_bytes = b""
    w_bytes += conv_W.astype("<f4").tobytes()
    w_bytes += conv_b.astype("<f4").tobytes()
    w_bytes += dense_W.astype("<f4").tobytes()
    w_bytes += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + w_bytes)


if __name__ == "__main__":
    main()
```
```c
/* 1D CNN inference for anomaly detection: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], in_ch = hd[2], out_ch = hd[3], kernel = hd[4], padding = hd[5], C = hd[6];
    if (d != 64 || in_ch != 1 || out_ch != 8 || kernel != 5 || padding != 2 || C != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    long expected = 28 + 4L * (out_ch * kernel + out_ch + C * out_ch + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 7);
    const float *conv_W = p; p += out_ch * kernel;
    const float *conv_b = p; p += out_ch;
    const float *dense_W = p; p += C * out_ch;
    const float *dense_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float input_f[64];
    float pooled[8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1]
        for (int j = 0; j < d; j++) {
            input_f[j] = (xi[j] - 127.5f) / 127.5f;
        }

        // Convolution + ReLU + Global Max Pool per filter
        for (int f = 0; f < out_ch; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel; kk++) {
                    int idx = t + kk - padding;
                    if (idx >= 0 && idx < d) {
                        sum += input_f[idx] * conv_W[f * kernel + kk];
                    }
                }
                float val = sum > 0.0f ? sum : 0.0f;
                if (val > max_val) max_val = val;
            }
            pooled[f] = max_val;
        }

        // Dense layer
        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = dense_b[c];
            for (int f = 0; f < out_ch; f++) {
                score += pooled[f] * dense_W[c * out_ch + f];
            }
            if (score > best_score) {
                best_score = score;
                best_class = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```