```hypothesis
The anomaly task requires detecting transient spikes, level shifts, and frequency changes in 64‑sample quantized sinusoids. A linear model on independent bytes cannot capture these temporal patterns. A tiny 1D CNN (16 filters, kernel 3, global average pooling) shares weights across time, learns local anomaly detectors, and pools globally for shift/frequency sensitivity. With only ~100 parameters it trains in seconds and adds negligible inference cost. If dev accuracy does not beat label‑linear by ≥1 pp, the CNN’s inductive bias is insufficient for this quantization/noise level.
```

```python
"""1D CNN for anomaly detection on 64‑sample quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: dequantize -> Conv1d(1->16, k=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(16->2).
Exported weights: magic, n_filters, kernel_size, input_len, n_classes; then float32 arrays."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
N_FILTERS, KERNEL_SIZE = 16, 3
PAD = KERNEL_SIZE // 2  # 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    # load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64

    # dequantize: (x/255)*8 - 4  -> range [-4, 4]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # (n, 64)

    # parameters
    rng = np.random.default_rng(SEED)
    # conv weights: (n_filters, kernel_size)
    W_conv = (rng.uniform(-1, 1, (N_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    # linear weights: (n_classes, n_filters)
    W_lin = (rng.uniform(-1, 1, (2, N_FILTERS)) * math.sqrt(6.0 / N_FILTERS)).astype(np.float32)
    b_lin = np.zeros(2, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # pre‑compute padded input matrix for convolution (im2col)
    # X_pad: (n, 66) with zeros on both sides
    X_pad = np.pad(X, ((0, 0), (PAD, PAD)), mode='constant')  # (n, 66)
    # stride_tricks to get windows (n, 64, 3)
    from numpy.lib.stride_tricks import sliding_window_view
    X_win = sliding_window_view(X_pad, KERNEL_SIZE, axis=1)  # (n, 64, 3)
    X_col = X_win.reshape(-1, KERNEL_SIZE)  # (n*64, 3)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_col = X_col[idx.reshape(-1, 1) * 64 + np.arange(64)].reshape(-1, KERNEL_SIZE)  # (batch*64, 3)
            yy = np.repeat(y[idx], 64)  # not used directly; we need per-window labels? No, labels are per record.
            # Actually we need to compute loss per record, not per window.
            # We'll do forward per record in batch.
            # Let's process batch by batch with record-level operations.
            pass

    # The above im2col approach complicates per-record loss. Instead, do forward per record in batch.
    # Re‑implement training loop with record-level operations for clarity.

    # Re‑initialize params (same seed)
    rng = np.random.default_rng(SEED)
    W_conv = (rng.uniform(-1, 1, (N_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    W_lin = (rng.uniform(-1, 1, (2, N_FILTERS)) * math.sqrt(6.0 / N_FILTERS)).astype(np.float32)
    b_lin = np.zeros(2, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]  # (b, 64)
            y_batch = y[idx]  # (b,)
            bsize = len(idx)

            # forward
            # pad
            x_pad = np.pad(x_batch, ((0, 0), (PAD, PAD)), mode='constant')  # (b, 66)
            # sliding windows
            x_win = sliding_window_view(x_pad, KERNEL_SIZE, axis=1)  # (b, 64, 3)
            # conv: (b, 64, 16) = x_win @ W_conv.T + b_conv
            conv_out = np.einsum('bik,ok->bio', x_win, W_conv) + b_conv  # (b, 64, 16)
            relu_out = np.maximum(conv_out, 0.0)
            # global average pooling
            gap = relu_out.mean(axis=1)  # (b, 16)
            # linear
            logits = gap @ W_lin.T + b_lin  # (b, 2)

            # softmax cross‑entropy
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient of loss wrt logits
            dlogits = probs.copy()
            dlogits[np.arange(bsize), y_batch] -= 1.0
            dlogits /= bsize

            # backward linear
            dW_lin = dlogits.T @ gap + L2 * W_lin
            db_lin = dlogits.sum(axis=0)
            dgap = dlogits @ W_lin  # (b, 16)

            # backward gap
            drelu = dgap[:, None, :] / 64.0  # (b, 1, 16) broadcast to (b, 64, 16)

            # backward ReLU
            dconv = drelu * (conv_out > 0.0)

            # backward conv
            # dW_conv = sum over batch and positions of dconv[b, pos, f] * x_win[b, pos, :]
            # x_win: (b, 64, 3), dconv: (b, 64, 16)
            dW_conv = np.einsum('bip,bio->op', x_win, dconv) + L2 * W_conv
            db_conv = dconv.sum(axis=(0, 1))

            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    # magic: 0x434E4E31 ('CNN1')
    magic = 0x434E4E31
    header = struct.pack("<5i", magic, N_FILTERS, KERNEL_SIZE, d, 2)
    # order: W_conv (16,3), b_conv (16), W_lin (2,16), b_lin (2)
    blob = header
    blob += W_conv.astype("<f4").tobytes()
    blob += b_conv.astype("<f4").tobytes()
    blob += W_lin.astype("<f4").tobytes()
    blob += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for anomaly detection: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized [-4,4]). Output: one byte class (0/1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_filters = (int)hd[1], kernel_size = (int)hd[2], input_len = (int)hd[3], n_classes = (int)hd[4];
    if (n_filters != 16 || kernel_size != 3 || input_len != 64 || n_classes != 2) {
        fprintf(stderr, "unexpected architecture params\n"); return 3;
    }
    size_t expected = 20 + (16*3 + 16 + 2*16 + 2) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + 16 * 3;
    const float *W_lin = b_conv + 16;
    const float *b_lin = W_lin + 2 * 16;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float padded[66];
    float conv_out[64][16];
    float gap[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // dequantize and pad
        padded[0] = 0.0f; padded[65] = 0.0f;
        for (int j = 0; j < 64; j++) {
            // (byte/255)*8 - 4
            padded[j + 1] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        // convolution + ReLU
        for (int f = 0; f < 16; f++) {
            const float *w = W_conv + f * 3;
            float bias = b_conv[f];
            for (int p = 0; p < 64; p++) {
                float sum = bias;
                sum += padded[p]     * w[0];
                sum += padded[p + 1] * w[1];
                sum += padded[p + 2] * w[2];
                conv_out[p][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global average pooling
        for (int f = 0; f < 16; f++) {
            float sum = 0.0f;
            for (int p = 0; p < 64; p++) sum += conv_out[p][f];
            gap[f] = sum / 64.0f;
        }

        // linear layer
        for (int c = 0; c < 2; c++) {
            float sum = b_lin[c];
            const float *w = W_lin + c * 16;
            for (int f = 0; f < 16; f++) sum += gap[f] * w[f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```