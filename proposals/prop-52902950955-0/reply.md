```hypothesis
Family: anomcnn (tiny 1D CNN with global average pooling).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small CNN can detect with shared weights across the 64 time steps. Global average pooling aggregates evidence across time, and per-position z-score normalization handles the quantized input distribution.
Failure: If dev accuracy < 0.97 or CPU cost > 60000 instructions/item, it does not improve the accuracy‑cost front.
```

```python
"""anomcnn: tiny 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-position z-score normalization -> 1D conv (K filters, kernel 3, padding 1)
-> ReLU -> global average pooling -> linear (2 classes).
Exported weights: magic 0x414E4F4D, d, K, C; float32 mean[d], std[d],
conv_w[K][3], conv_b[K], fc_w[K][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

K = 16          # number of convolutional filters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x414E4F4D  # "ANOM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position z-score on training data
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (n, d)

    n = Xn.shape[0]

    # --- model parameters ---
    # conv: (K, 3), bias (K,)
    # fc:   (K, C), bias (C,)
    conv_w = (rng.uniform(-1, 1, (K, 3)) * math.sqrt(6.0 / 3)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_w   = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    fc_b   = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # precompute padded indices for convolution (kernel 3, padding 1)
    # we'll use im2col per batch
    def forward_batch(x_batch):   # x_batch: (B, d) float32
        B = x_batch.shape[0]
        # pad
        x_pad = np.zeros((B, d + 2), np.float32)
        x_pad[:, 1:-1] = x_batch
        # im2col -> (B*d, 3)
        patches = np.lib.stride_tricks.sliding_window_view(x_pad, 3, axis=1).reshape(B * d, 3)
        # conv
        conv_out = patches @ conv_w.T + conv_b          # (B*d, K)
        conv_out = conv_out.reshape(B, d, K)
        # ReLU
        h = np.maximum(conv_out, 0)
        # global average pooling
        pooled = h.mean(axis=1)                         # (B, K)
        # linear
        logits = pooled @ fc_w + fc_b                   # (B, C)
        return logits, pooled, h, patches

    def loss_grad(logits, y_batch):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return (probs / B).astype(np.float32)

    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx].astype(np.float32)
            yb = y[idx]

            logits, pooled, h, patches = forward_batch(xb)
            g_logits = loss_grad(logits, yb)            # (B, C)

            # --- backward ---
            # fc
            g_fc_w = pooled.T @ g_logits + L2 * fc_w    # (K, C)
            g_fc_b = g_logits.sum(axis=0)               # (C,)
            g_pooled = g_logits @ fc_w.T                # (B, K)

            # global average pooling
            B, d, K_ = h.shape
            g_h = g_pooled[:, None, :] / d              # (B, 1, K) -> broadcast to (B, d, K)

            # ReLU
            g_h[h == 0] = 0

            # conv
            g_h_flat = g_h.reshape(B * d, K)            # (B*d, K)
            g_conv_w = patches.T @ g_h_flat + L2 * conv_w   # (3, K) -> transpose to (K, 3)
            g_conv_w = g_conv_w.T
            g_conv_b = g_h_flat.sum(axis=0)             # (K,)

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # --- export weights ---
    # convert mean, std to float32
    mean32 = mean.astype(np.float32)
    std32 = std.astype(np.float32)
    # pack
    header = struct.pack("<4i", MAGIC, d, K, C)
    body = (mean32.tobytes() + std32.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* anomcnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (uint8). Output record: 1 byte (class 0 or 1).
 * Weights format: magic 0x414E4F4D, int32 d, K, C; float32 mean[d], std[d],
 * conv_w[K][3], conv_b[K], fc_w[K][C], fc_b[C]. */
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
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected d=%d C=%d\n", d, C); return 3; }
    long expected = 16L + 4L * d * 2 + 4L * (K * 3 + K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += K * 3;
    const float *conv_b = ptr; ptr += K;
    const float *fc_w   = ptr; ptr += K * C;
    const float *fc_b   = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *x_norm = malloc(d * sizeof(float));
    float *padded = malloc((d + 2) * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // pad
        padded[0] = 0.0f;
        memcpy(padded + 1, x_norm, d * sizeof(float));
        padded[d + 1] = 0.0f;

        // convolution (kernel 3, padding 1)
        for (int fi = 0; fi < K; fi++) {
            const float *w = conv_w + fi * 3;
            float b = conv_b[fi];
            for (int j = 0; j < d; j++) {
                float sum = b;
                sum += padded[j]     * w[0];
                sum += padded[j + 1] * w[1];
                sum += padded[j + 2] * w[2];
                conv_out[fi * d + j] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // global average pooling
        for (int fi = 0; fi < K; fi++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[fi * d + j];
            pooled[fi] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int fi = 0; fi < K; fi++) sum += pooled[fi] * fc_w[fi * C + c];
            logits[c] = sum;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(padded); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```