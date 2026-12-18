```hypothesis
Family: label-cnn1d — a tiny 1D CNN (one conv layer, kernel 5, 8 filters, ReLU, global average pooling, 8→2 dense) with per-position z-score normalization. The anomalies (spikes, level shifts, frequency changes) are local temporal patterns that a linear per-byte model cannot capture; a width-5 convolution sees 5-sample neighborhoods and detects derivative/shape changes. Expected dev accuracy > label-linear; if dev accuracy ≤ label-linear or inference cost > 2× label-linear, the hypothesis fails.
```
```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: input (d,1) -> per-pos z-score -> Conv1D(8 filters, k=5, pad=2) -> ReLU -> GAP -> Dense(2).
Exported weights: magic 0x434E4E31, d, C, H=8, K=5; float32 mean[d], std[d], W_conv[8][5], b_conv[8], W_fc[8][2], b_fc[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H, K = 8, 5  # filters, kernel size (odd)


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
    C = card["classes"]
    d = X.shape[1]
    assert K % 2 == 1 and K <= d
    pad = K // 2

    rng = np.random.default_rng(SEED)

    # Per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, d)

    # Pad for 'same' conv
    Xp = np.pad(Xn, ((0, 0), (pad, pad)), mode='edge')  # (n, d+2*pad)

    # Init weights: He init for conv (fan_in = K), Xavier for fc
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (H, K)).astype(np.float32))
    b_conv = np.zeros(H, np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32))
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xp[idx]          # (b, d+2p)
            yy = y[idx]          # (b,)
            b = x.shape[0]

            # Forward: conv -> ReLU -> GAP -> fc
            # conv: (b, d, H)
            conv_out = np.zeros((b, d, H), np.float32)
            for h in range(H):
                w = W_conv[h]    # (K,)
                for k in range(K):
                    conv_out[:, :, h] += x[:, k:k+d] * w[k]
            conv_out += b_conv
            relu_out = np.maximum(conv_out, 0)  # (b, d, H)
            gap = relu_out.mean(axis=1)         # (b, H)
            logits = gap @ W_fc + b_fc          # (b, C)

            # Softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # Backprop fc
            grad_W_fc = gap.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ W_fc.T  # (b, H)

            # Backprop GAP
            grad_relu = grad_gap[:, None, :] / d  # (b, 1, H) -> broadcast to (b, d, H)

            # Backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = grad_conv.sum(axis=(0, 1))
            for h in range(H):
                for k in range(K):
                    grad_W_conv[h, k] = (grad_conv[:, :, h] * x[:, k:k+d]).sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, C, H, K; mean[d], std[d], W_conv[H][K], b_conv[H], W_fc[H][C], b_fc[C]
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, C, H, K)
    body = (mu.tobytes() + sd.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN: per-pos z-score -> Conv1D(8 filters, k=5, pad=2) -> ReLU -> GAP -> Dense(2) -> argmax.
 * Weights format (little-endian): magic(0x434E4E31), d, C, H, K; float32 mean[d], std[d], W_conv[H][K], b_conv[H], W_fc[H][C], b_fc[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], H = hd[3], K = hd[4];
    int pad = K / 2;
    if (C != 2 || H != 8 || K != 5 || d != 64 || K % 2 == 0 || pad >= d) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)H * K + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)H * K;
    const float *W_fc = b_conv + H;
    const float *b_fc = W_fc + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * H);
    float *gap = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Per-position z-score
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv1D with padding='same' (edge replicate)
        // xn padded: indices -pad .. d-1+pad, replicate edges
        for (int h = 0; h < H; h++) {
            const float *w = W_conv + (long)h * K;
            float bias = b_conv[h];
            for (int j = 0; j < d; j++) {
                float acc = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx < 0) idx = 0;
                    else if (idx >= d) idx = d - 1;
                    acc += xn[idx] * w[kk];
                }
                conv_out[(long)j * H + h] = acc > 0.0f ? acc : 0.0f;  // ReLU fused
            }
        }

        // Global average pooling
        for (int h = 0; h < H; h++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[(long)j * H + h];
            gap[h] = sum / d;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            for (int h = 0; h < H; h++) acc += gap[h] * W_fc[(long)h * C + c];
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