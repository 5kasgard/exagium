```hypothesis
We propose "label-cnn1d": a tiny 1D CNN with 8 filters of kernel size 3, global average pooling, and a linear classifier. The 64-sample quantized sinusoids exhibit local temporal patterns (spikes, level shifts, frequency changes) that convolutions capture better than per-position linear features. The model adds only ~1.5k multiply-adds per item. If dev accuracy does not exceed label-linear by ≥1%, the family is not justified.
```

```python
"""label-cnn1d: 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: input (64,1) -> Conv1D(8 filters, kernel=3, same pad) -> ReLU -> GlobalAvgPool -> Linear(2) -> logits.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x434E4E31, int32[6] (magic, L, C_in, F, K, C), then float32 arrays:
conv_w[F][C_in][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E4E31  # "CNN1"
IN_LEN, IN_CH, NUM_FILT, KERNEL, NUM_CLS = 64, 1, 8, 3, 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == IN_LEN
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, IN_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5
    X = X.reshape(n, IN_LEN, IN_CH)

    rng = np.random.default_rng(SEED)

    # He initialization
    conv_w = (rng.normal(0, math.sqrt(2.0 / (IN_CH * KERNEL)), (NUM_FILT, IN_CH, KERNEL))).astype(np.float32)
    conv_b = np.zeros(NUM_FILT, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / NUM_FILT), (NUM_FILT, NUM_CLS))).astype(np.float32)
    fc_b = np.zeros(NUM_CLS, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute im2col indices for same padding (kernel=3)
    # For each position l in 0..63, the window covers l-1, l, l+1 with zero padding.
    # We'll implement im2col on the fly in the loop for simplicity (small sizes).

    def forward_batch(x_batch):
        """x_batch: (B, L, C_in) -> returns logits, conv_pre, pool_out, windows"""
        B, L, C = x_batch.shape
        # Pad
        x_pad = np.pad(x_batch, ((0, 0), (1, 1), (0, 0)), mode='constant')
        # im2col: (B, L, C*K)
        windows = np.lib.stride_tricks.sliding_window_view(x_pad, (KERNEL, C), axis=(1, 2))
        windows = windows.reshape(B, L, -1)  # (B, L, C*K)
        conv_pre = windows @ conv_w.reshape(-1, NUM_FILT) + conv_b  # (B, L, F)
        conv_out = np.maximum(conv_pre, 0)
        pool_out = conv_out.mean(axis=1)  # (B, F)
        logits = pool_out @ fc_w + fc_b  # (B, C)
        return logits, conv_pre, pool_out, windows

    def loss_grad(logits, y_batch):
        B = logits.shape[0]
        # Softmax + cross-entropy gradient
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B  # (B, C)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch, y_batch = X[idx], y[idx]
            logits, conv_pre, pool_out, windows = forward_batch(x_batch)
            dlogits = loss_grad(logits, y_batch)  # (B, C)

            # fc gradients
            dfc_w = pool_out.T @ dlogits + L2 * fc_w  # (F, C)
            dfc_b = dlogits.sum(axis=0)               # (C)

            # pool_out gradient
            dpool_out = dlogits @ fc_w.T  # (B, F)

            # conv_out gradient (broadcast over L)
            dconv_out = dpool_out[:, None, :] / IN_LEN  # (B, 1, F) -> (B, L, F) via broadcasting
            # ReLU gradient
            dconv_pre = dconv_out * (conv_pre > 0)  # (B, L, F)

            # conv_w gradient: sum over B and L of dconv_pre[b,l,f] * windows[b,l,:]
            # Reshape: dconv_pre (B, L, F) -> (F, B*L), windows (B, L, C*K) -> (B*L, C*K)
            dconv_w = dconv_pre.transpose(2, 0, 1).reshape(NUM_FILT, -1) @ windows.reshape(-1, IN_CH * KERNEL)
            dconv_w += L2 * conv_w.reshape(NUM_FILT, -1)
            dconv_w = dconv_w.reshape(NUM_FILT, IN_CH, KERNEL)
            dconv_b = dconv_pre.sum(axis=(0, 1))

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    header = struct.pack("<7i", MAGIC, IN_LEN, IN_CH, NUM_FILT, KERNEL, NUM_CLS, 0)  # last 0 reserved
    # Ensure float32 little-endian
    out = header
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int L = hd[1], C_in = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (L != 64 || C_in != 1 || F != 8 || K != 3 || C != 2) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    size_t expected = 28 + (size_t)F * C_in * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 7);
    const float (*conv_w)[3] = (const float (*)[3])p; p += F * 3;
    const float *conv_b = p; p += F;
    const float (*fc_w)[2] = (const float (*)[2])p; p += F * 2;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64];
    float conv_out[64][8];
    float pool_out[8];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize to [-1, 1]
        for (int j = 0; j < 64; j++) in_f[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution with same padding (kernel=3)
        for (int f = 0; f < 8; f++) {
            const float *w = conv_w[f];
            float b = conv_b[f];
            for (int l = 0; l < 64; l++) {
                float sum = b;
                // indices: l-1, l, l+1
                if (l > 0) sum += in_f[l - 1] * w[0];
                sum += in_f[l] * w[1];
                if (l < 63) sum += in_f[l + 1] * w[2];
                conv_out[l][f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < 8; f++) {
            float sum = 0.0f;
            for (int l = 0; l < 64; l++) sum += conv_out[l][f];
            pool_out[f] = sum / 64.0f;
        }

        // Linear layer
        for (int c = 0; c < 2; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < 8; f++) sum += pool_out[f] * fc_w[f][c];
            logits[c] = sum;
        }

        // Argmax
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```