```hypothesis
Family: label-conv1d — a tiny 1D CNN (kernel=3, 16 channels, global average pooling, 2-class head).
Why: Anomalies are local temporal disruptions (spikes, frequency shifts) in 64-sample sinusoids; a width-3 convolution
     detects these patterns with far fewer parameters than an MLP and no recurrent overhead. Per-position z-scoring
     (like label-linear) handles the quantized ordinal inputs. Expected: > label-linear accuracy at ~2× its instructions.
Fail signal: dev accuracy ≤ label-linear or inference cost > 3× label-linear.
```
```python
"""label-conv1d: tiny 1D CNN for fixed-size ordinal byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1D(kernel=3, C_in=1, C_out=16, padding=1) → ReLU
→ GlobalAvgPool → Dense(16→2). Deterministic (seed=1), Adam, L2, single-threaded.
Weights format (little-endian):
  uint32 magic=0x434E5631 ('CNV1'), int32 d, int32 C_out, int32 C, int32 ksize
  float32 mean[d], std[d]              # per-position normalization
  float32 conv_w[C_out][ksize]         # kernel weights (in_ch=1)
  float32 conv_b[C_out]
  float32 fc_w[C_out][C], fc_b[C]
"""
import json, math, struct, sys

import numpy as np

C_OUT = 16
KERNEL = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
PAD = KERNEL // 2  # =1 for kernel=3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2 and d == 64

    # Per-position z-score (ordinal only per card)
    rng = np.random.default_rng(SEED)
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mu) / sd)  # [N, d]

    # Conv1D weights: [C_out, kernel], bias [C_out]
    # He init for ReLU
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL), (C_OUT, KERNEL)).astype(np.float32))
    conv_b = np.zeros(C_OUT, np.float32)
    # FC: [C_out, C], bias [C]
    fc_w = (rng.normal(0, math.sqrt(2.0 / C_OUT), (C_OUT, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]           # [B, d]
            yy = y[idx]          # [B]

            # Forward: conv → ReLU → GlobalAvgPool → FC → softmax
            B = x.shape[0]
            # Pad: [B, d + 2*pad]
            x_pad = np.pad(x, ((0, 0), (PAD, PAD)), mode='constant')
            # Conv: for each output channel, slide kernel
            conv_out = np.zeros((B, d, C_OUT), np.float32)
            for c_out in range(C_OUT):
                for k in range(KERNEL):
                    conv_out[:, :, c_out] += x_pad[:, k:k+d] * conv_w[c_out, k]
                conv_out[:, :, c_out] += conv_b[c_out]
            # ReLU
            h = np.maximum(conv_out, 0)
            # Global average pool over time (d positions)
            gap = h.mean(axis=1)  # [B, C_out]
            # FC
            logits = gap @ fc_w + fc_b  # [B, C]

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)  # [B, C]

            # Backprop
            # FC grads
            grad_fc_w = gap.T @ grad_logits + L2 * fc_w   # [C_out, C]
            grad_fc_b = grad_logits.sum(axis=0)           # [C]
            grad_gap = grad_logits @ fc_w.T               # [B, C_out]

            # Pool grad: distribute equally over d positions
            grad_h = grad_gap[:, None, :] / d             # [B, 1, C_out] → broadcast to [B, d, C_OUT]
            # ReLU grad
            grad_conv = grad_h * (conv_out > 0)           # [B, d, C_out]

            # Conv grads
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for c_out in range(C_OUT):
                grad_conv_b[c_out] = grad_conv[:, :, c_out].sum()
                for k in range(KERNEL):
                    grad_conv_w[c_out, k] = (grad_conv[:, :, c_out] * x_pad[:, k:k+d]).sum() + L2 * conv_w[c_out, k]

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t = 1  # we'll track globally
            # Use a single global step counter
            # (simplified: track t outside loop)
            pass  # placeholder; we'll restructure with global t

    # Restructure with global step counter
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]
            B = x.shape[0]

            x_pad = np.pad(x, ((0, 0), (PAD, PAD)), mode='constant')
            conv_out = np.zeros((B, d, C_OUT), np.float32)
            for c_out in range(C_OUT):
                for k in range(KERNEL):
                    conv_out[:, :, c_out] += x_pad[:, k:k+d] * conv_w[c_out, k]
                conv_out[:, :, c_out] += conv_b[c_out]
            h = np.maximum(conv_out, 0)
            gap = h.mean(axis=1)
            logits = gap @ fc_w + fc_b

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)

            grad_fc_w = gap.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ fc_w.T

            grad_h = grad_gap[:, None, :] / d
            grad_conv = grad_h * (conv_out > 0)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for c_out in range(C_OUT):
                grad_conv_b[c_out] = grad_conv[:, :, c_out].sum()
                for k in range(KERNEL):
                    grad_conv_w[c_out, k] = (grad_conv[:, :, c_out] * x_pad[:, k:k+d]).sum() + L2 * conv_w[c_out, k]

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, C_out, C, ksize
    hdr = struct.pack("<5i", 0x434E5631, d, C_OUT, C, KERNEL)
    out = hdr + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D CNN: per-pos z-score → Conv1D(k=3, 16ch, pad=1) → ReLU → GlobalAvgPool → Dense(16→2) → argmax.
 * Weights: magic, d, C_out, C, k; float32 mean[d], std[d], conv_w[C_out][k], conv_b[C_out], fc_w[C_out][C], fc_b[C]. */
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
    int32_t *hdr = (int32_t *)wbuf;
    if (nw < 20 || hdr[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], C_out = hdr[2], C = hdr[3], ksize = hdr[4];
    if (d != 64 || C_out != 16 || C != 2 || ksize != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int pad = ksize / 2;
    long expected = 20L + 4L * (2L * d + (long)C_out * ksize + C_out + (long)C_out * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hdr + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)C_out * ksize;
    const float *fc_w = conv_b + C_out;
    const float *fc_b = fc_w + (long)C_out * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * C_out * sizeof(float));
    float *gap = malloc(C_out * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D with padding=1 (ksize=3)
        for (int c = 0; c < C_out; c++) {
            conv_b[c] = conv_b[c]; // silence unused warning in some builds
            for (int j = 0; j < d; j++) {
                float acc = conv_b[c];
                // kernel indices: j-1, j, j+1 with zero padding
                if (j - 1 >= 0) acc += x_norm[j - 1] * conv_w[c * 3 + 0];
                acc += x_norm[j] * conv_w[c * 3 + 1];
                if (j + 1 < d) acc += x_norm[j + 1] * conv_w[c * 3 + 2];
                // ReLU
                conv_out[j * C_out + c] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // Global average pool
        for (int c = 0; c < C_out; c++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[j * C_out + c];
            gap[c] = sum / d;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int u = 0; u < C_out; u++) acc += gap[u] * fc_w[u * C + c];
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```