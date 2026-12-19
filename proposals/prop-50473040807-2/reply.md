```hypothesis
Family: label-conv1d (1D convolution + global max pooling for fixed-size byte sequences).
Why: Anomalies are local temporal patterns (spikes, level-shift edges, frequency changes) that per-position linear models miss. A small 1D conv (8 filters, kernel 5) with ReLU and global max pooling captures shift-invariant local features at ~3k ops/item.
Failure signal: Dev accuracy ≤ label-linear baseline, or inference cost > 2× label-linear.
```
```python
"""label-conv1d: 1D conv (8 filters, kernel 5) + global max pool + linear for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exports: magic 0x434E5631, d=64, F=8, K=5, C=2; float32 mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K, C = 8, 5, 2  # filters, kernel size, classes
PAD = K // 2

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
    n, d = X.shape
    assert d == 64 and C == card["classes"]

    rng = np.random.default_rng(SEED)
    # Per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # He init for conv
    fan_in = K
    conv_w = rng.normal(0, math.sqrt(2.0 / fan_in), (F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Xavier for FC
    fc_w = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):  # x: (B, d)
        # conv1d with zero padding
        B = x.shape[0]
        xp = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')  # (B, d+2*pad)
        # manual conv for small kernel
        conv_out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += xp[:, k:k+d] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # global max pool over time
        pooled = conv_out.max(axis=1)  # (B, F)
        # FC
        logits = pooled @ fc_w + fc_b  # (B, C)
        return logits, pooled, conv_out

    def softmax_grad(logits, y_idx):
        # logits: (B, C), y_idx: (B,)
        B = logits.shape[0]
        max_log = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - max_log)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_idx] -= 1.0
        return probs / B  # (B, C)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, conv_out = forward(xb)
            g_logits = softmax_grad(logits, yb)  # (B, C)
            # FC grads
            g_fc_w = pooled.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            # Pooling grad: max pool backward
            g_pooled = g_logits @ fc_w.T  # (B, F)
            g_conv_out = np.zeros_like(conv_out)
            # For each sample, each filter, find max position(s) and route gradient
            for b in range(xb.shape[0]):
                for f in range(F):
                    max_val = conv_out[b, :, f].max()
                    mask = (conv_out[b, :, f] == max_val)
                    count = mask.sum()
                    if count > 0:
                        g_conv_out[b, mask, f] = g_pooled[b, f] / count
            # ReLU grad
            g_conv_out[conv_out == 0] = 0.0
            # Conv grads
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            xp = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')
            for f in range(F):
                for k in range(K):
                    g_conv_w[f, k] = np.sum(xp[:, k:k+d] * g_conv_out[:, :, f]) + L2 * conv_w[f, k]
                g_conv_b[f] = g_conv_out[:, :, f].sum()
            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, F, K, C
    hdr = struct.pack("<5i", 0x434E5631, d, F, K, C)
    out = hdr
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D conv (8 filters, kernel 5, zero pad) + ReLU + global max pool + linear -> 2 classes.
 * Weight format: magic 0x434E5631, d, F, K, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int PAD = K / 2;
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (d + d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std = p; p += d;
    const float *conv_w = p; p += (long)F * K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += (long)F * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D with zero padding
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j - PAD + kk;
                    if (idx >= 0 && idx < d) sum += norm[idx] * w[kk];
                }
                conv_out[j * F + f] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];  // j=0
            for (int j = 1; j < d; j++) {
                float v = conv_out[j * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```