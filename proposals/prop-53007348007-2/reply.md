```hypothesis
We propose "label-tinycnn": a shallow 1D CNN with per-position z-score normalization, 16 filters of kernel 5, ReLU, global average pooling, and a linear classifier. Anomalies (spikes, level shifts, frequency changes) are local temporal patterns that convolutions capture well, while the model stays tiny (~16k parameters) for low inference cost. Training uses Adam with fixed seed on the full 4000 training windows. Expected dev accuracy >0.97 (beating label-linear ~0.9695) at ~5k instructions/item. If dev accuracy ≤0.97, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
F = 16          # number of conv filters
K = 5           # kernel size
PAD = K // 2    # padding for same length

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sliding_window_view(x, window):
    # x: (B, 1, L) -> (B, L, window)
    B, _, L = x.shape
    strides = x.strides[0], x.strides[2], x.strides[2]
    return np.lib.stride_tricks.as_strided(x, shape=(B, L, window), strides=strides)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    assert d == 64 and C == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position normalization (z-score) on training set
    X_float = X_bytes.astype(np.float64)
    mean = X_float.mean(axis=0)
    std = X_float.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_float - mean) / std       # (n, 64)
    X_norm = X_norm.astype(np.float32)

    # Build lookup table for all 256 byte values per position
    norm_table = ((np.arange(256, dtype=np.float32) - mean.astype(np.float32)) / std.astype(np.float32)).T  # (64, 256)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    # Conv: (F, K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # FC: (F, C)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Training loop
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]               # (B, 64)
            yy = y[idx]

            # Forward
            # Pad input: (B, 1, 64+2*PAD)
            x_pad = np.pad(x[:, None, :], ((0,0),(0,0),(PAD,PAD)), mode='constant')
            # Patches: (B, 64, K)
            patches = sliding_window_view(x_pad, K)
            # Conv: (B, 64, F)
            conv_out = np.einsum('bik,fk->bif', patches, conv_w) + conv_b
            # ReLU
            h = np.maximum(conv_out, 0)
            # Global average pooling: (B, F)
            gap = h.mean(axis=1)
            # Logits: (B, C)
            logits = gap @ fc_w + fc_b

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            dlogits = probs / len(yy)                     # (B, C)

            # Backward FC
            dfc_w = gap.T @ dlogits + L2 * fc_w           # (F, C)
            dfc_b = dlogits.sum(axis=0)                   # (C)
            dgap = dlogits @ fc_w.T                       # (B, F)

            # Backward pooling (average)
            dh = dgap[:, None, :] / 64.0                  # (B, 1, F) -> broadcast to (B, 64, F)
            dh = np.broadcast_to(dh, h.shape)             # (B, 64, F)
            # ReLU gradient
            dh *= (h > 0)

            # Backward conv
            dconv_out = dh                                # (B, 64, F)
            dconv_w = np.einsum('bik,bif->fk', patches, dconv_out) + L2 * conv_w   # (F, K)
            dconv_b = dconv_out.sum(axis=(0,1))           # (F)

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Magic: 0x54494E59 ("TINY")
    # Format: int32 magic, d, F, K, C; then norm_table (d*256 float32), conv_w (F*K), conv_b (F), fc_w (F*C), fc_b (C)
    magic = 0x54494E59
    header = struct.pack("<5i", magic, d, F, K, C)
    blob = header
    blob += norm_table.astype("<f4").tobytes()
    blob += conv_w.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += fc_w.astype("<f4").tobytes()
    blob += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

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
    if (nw < 20 || hd[0] != 0x54494E59) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K != 5) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20
        + (size_t)d * 256 * 4
        + (size_t)F * K * 4
        + (size_t)F * 4
        + (size_t)F * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *norm_table = (const float *)(wb + 20);
    const float *conv_w = (const float *)(norm_table + d * 256);
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *padded = malloc((d + 2 * (K/2)) * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *gap = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int pad = K / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize using lookup table
        for (int j = 0; j < d; j++) {
            padded[pad + j] = norm_table[j * 256 + xi[j]];
        }
        // Pad with zeros (constant padding)
        for (int j = 0; j < pad; j++) padded[j] = 0.0f;
        for (int j = 0; j < pad; j++) padded[d + pad + j] = 0.0f;

        // Convolution
        for (int f = 0; f < F; f++) {
            float bias = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    sum += padded[t + kk] * conv_w[f * K + kk];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            gap[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += gap[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(padded); free(conv_out); free(gap); free(logits);
    free(wb); if (x) free(x);
    return 0;
}
```