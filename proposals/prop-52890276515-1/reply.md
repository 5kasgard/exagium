```hypothesis
Family: label-tconv1d. A tiny 1D CNN (two 3×3 conv layers, 8 channels each, ReLU, global average pooling, linear head) operates on per-position z-scored bytes. The 64-step quantized sinusoids with injected spike/shift/freq anomalies produce local temporal signatures (sharp derivatives, sustained offsets, period changes) that small dilated receptive fields capture efficiently. With ~250 params it should exceed label-linear's 0.9695 dev accuracy at lower inference cost. If dev accuracy ≤0.9695 or instructions/item ≥50k, the hypothesis fails.
```
```python
"""label-tconv1d: tiny 1D CNN for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score → Conv1d(1→8,k=3,pad=1) → ReLU → Conv1d(8→8,k=3,pad=1) → ReLU → GlobalAvgPool → Linear(8→2).
Exported weights: magic 0x54433144, d=64, C=2; float32 mean[64], std[64], conv1_w[8,1,3], conv1_b[8], conv2_w[8,8,3], conv2_b[8], fc_w[2,8], fc_b[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
C1, C2 = 8, 8  # channels
K = 3  # kernel size

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def conv1d_forward(x, w, b):  # x: (B, Cin, L), w: (Cout, Cin, K) -> (B, Cout, L)
    B, Cin, L = x.shape
    Cout, _, K = w.shape
    pad = K // 2
    xp = np.pad(x, ((0,0),(0,0),(pad,pad)), mode='constant')
    out = np.zeros((B, Cout, L), np.float32)
    for i in range(L):
        patch = xp[:, :, i:i+K]  # (B, Cin, K)
        for c in range(Cout):
            out[:, c, i] = (patch * w[c][None, :, :]).sum(axis=(1,2)) + b[c]
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 64
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # per-position z-score
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, 64)
    Xn = Xn[:, None, :]     # (n, 1, 64)

    # init weights (He uniform for ReLU)
    conv1_w = rng.uniform(-1, 1, (C1, 1, K)).astype(np.float32) * math.sqrt(6.0 / (1 * K))
    conv1_b = np.zeros(C1, np.float32)
    conv2_w = rng.uniform(-1, 1, (C2, C1, K)).astype(np.float32) * math.sqrt(6.0 / (C1 * K))
    conv2_b = np.zeros(C2, np.float32)
    fc_w = rng.uniform(-1, 1, (C, C2)).astype(np.float32) * math.sqrt(6.0 / C2)
    fc_b = np.zeros(C, np.float32)

    params = [conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, 1, 64)
            yy = y[idx]

            # forward
            h1 = conv1d_forward(x, conv1_w, conv1_b)
            h1_relu = np.maximum(h1, 0)
            h2 = conv1d_forward(h1_relu, conv2_w, conv2_b)
            h2_relu = np.maximum(h2, 0)
            gap = h2_relu.mean(axis=2)           # (B, C2)
            logits = gap @ fc_w.T + fc_b         # (B, C)

            # backward
            g_logits = softmax_grad(logits, yy)  # (B, C)
            g_fc_w = g_logits.T @ gap + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            g_gap = g_logits @ fc_w              # (B, C2)
            g_h2_relu = g_gap[:, :, None] / 64.0  # (B, C2, 1) broadcast over L
            g_h2 = g_h2_relu * (h2 > 0)
            # conv2 grad
            g_conv2_w = np.zeros_like(conv2_w)
            g_conv2_b = g_h2.sum(axis=(0,2))
            B, _, L = h1_relu.shape
            for c2 in range(C2):
                for c1 in range(C1):
                    for k in range(K):
                        g_conv2_w[c2, c1, k] = (h1_relu[:, c1, k:k+L] * g_h2[:, c2, :]).sum() + L2 * conv2_w[c2, c1, k]
            # grad to h1_relu
            g_h1_relu = np.zeros_like(h1_relu)
            for c2 in range(C2):
                for c1 in range(C1):
                    wk = conv2_w[c2, c1]  # (K,)
                    gh = g_h2[:, c2, :]   # (B, L)
                    for k in range(K):
                        g_h1_relu[:, c1, k:k+L] += gh * wk[k]
            g_h1 = g_h1_relu * (h1 > 0)
            # conv1 grad
            g_conv1_w = np.zeros_like(conv1_w)
            g_conv1_b = g_h1.sum(axis=(0,2))
            for c1 in range(C1):
                for k in range(K):
                    g_conv1_w[c1, 0, k] = (x[:, 0, k:k+L] * g_h1[:, c1, :]).sum() + L2 * conv1_w[c1, 0, k]

            grads = [g_conv1_w, g_conv1_b, g_conv2_w, g_conv2_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, d, C; then mean[64], std[64], conv1_w[8,1,3], conv1_b[8], conv2_w[8,8,3], conv2_b[8], fc_w[2,8], fc_b[2]
    magic = 0x54433144  # 'TC1D'
    out = struct.pack("<3i", magic, d, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv1_w.astype("<f4").tobytes()
    out += conv1_b.astype("<f4").tobytes()
    out += conv2_w.astype("<f4").tobytes()
    out += conv2_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tconv1d inference: ./infer weights.bin in.rec N
 * 1D CNN: per-pos z-score -> Conv1d(1->8,k=3,pad=1) -> ReLU -> Conv1d(8->8,k=3,pad=1) -> ReLU -> GlobalAvgPool -> Linear(8->2).
 * Weights layout (float32, little-endian): magic 0x54433144, d=64, C=2; mean[64], std[64], conv1_w[8,1,3], conv1_b[8], conv2_w[8,8,3], conv2_b[8], fc_w[2,8], fc_b[2].
 * Output: one byte per record (class index 0/1). */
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

#define MAX(a,b) ((a) > (b) ? (a) : (b))

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *hd = (float *)slurp(argv[1], &nw);
    if (nw < 12 || *(uint32_t *)hd != 0x54433144) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], C = (int)hd[2];
    if (d != 64 || C != 2) { fprintf(stderr, "bad dims d=%d C=%d\n", d, C); return 3; }
    const float *p = hd + 3;
    const float *mean = p; p += 64;
    const float *std  = p; p += 64;
    const float *conv1_w = p; p += 8 * 1 * 3;  // [8][1][3]
    const float *conv1_b = p; p += 8;
    const float *conv2_w = p; p += 8 * 8 * 3;  // [8][8][3]
    const float *conv2_b = p; p += 8;
    const float *fc_w = p; p += 2 * 8;         // [2][8]
    const float *fc_b = p; p += 2;
    long expected = 12 + 64*2 + 8*3 + 8 + 8*8*3 + 8 + 2*8 + 2;
    if (nw != expected * 4) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected*4); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_buf[64];
    float h1[8][64];
    float h2[8][64];
    float gap[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score input
        for (int j = 0; j < d; j++) in_buf[j] = (xi[j] - mean[j]) / std[j];

        // conv1: 1->8, k=3, pad=1
        for (int c = 0; c < 8; c++) {
            float b = conv1_b[c];
            for (int j = 0; j < d; j++) {
                float acc = b;
                for (int kk = 0; kk < 3; kk++) {
                    int idx = j + kk - 1;
                    if (idx >= 0 && idx < d) acc += in_buf[idx] * conv1_w[(c*1 + 0)*3 + kk];
                }
                h1[c][j] = acc > 0.0f ? acc : 0.0f;  // ReLU fused
            }
        }

        // conv2: 8->8, k=3, pad=1
        for (int c = 0; c < 8; c++) {
            float b = conv2_b[c];
            for (int j = 0; j < d; j++) {
                float acc = b;
                for (int c1 = 0; c1 < 8; c1++) {
                    for (int kk = 0; kk < 3; kk++) {
                        int idx = j + kk - 1;
                        if (idx >= 0 && idx < d) acc += h1[c1][idx] * conv2_w[(c*8 + c1)*3 + kk];
                    }
                }
                h2[c][j] = acc > 0.0f ? acc : 0.0f;  // ReLU fused
            }
        }

        // global average pool
        for (int c = 0; c < 8; c++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += h2[c][j];
            gap[c] = sum / d;
        }

        // fc: 8->2
        for (int c = 0; c < 2; c++) {
            float acc = fc_b[c];
            for (int k = 0; k < 8; k++) acc += gap[k] * fc_w[c*8 + k];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```