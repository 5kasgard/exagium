```hypothesis
We propose a tiny 1D CNN (cnn1d) with one convolutional layer (16 filters, kernel 3, padding 1), ReLU, global average pooling, and a linear classifier. The 64-sample quantized sinusoids exhibit local anomalies (spikes, level shifts, frequency changes) that are translation-invariant; a small CNN captures these patterns better than per-position linear models while adding only ~1k parameters. Training uses the same Adam/L2 schedule as label-linear for determinism. If dev accuracy falls below 0.97, the model lacks capacity for this task.
```
```python
"""cnn1d: one conv1d layer (16 filters, kernel 3) + global average pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CONV_CH = 16
KERNEL = 3
PADDING = 1  # (KERNEL-1)//2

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
    C = card["classes"]
    assert d == 64 and C == 2 and KERNEL == 3 and PADDING == 1

    rng = np.random.default_rng(SEED)

    # per-position z-scoring
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = ((Xf - mean) / std).astype(np.float32)  # (n, d)

    # init weights
    # conv: (CONV_CH, KERNEL)
    W_conv = (rng.uniform(-1, 1, (CONV_CH, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(CONV_CH, np.float32)
    # dense: (CONV_CH, C)
    W_dense = (rng.uniform(-1, 1, (CONV_CH, C)) * math.sqrt(6.0 / CONV_CH)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx]          # (B, d)
            yb = y[idx]           # (B,)
            B = xb.shape[0]

            # pad for convolution (padding=1 on both sides)
            xb_pad = np.pad(xb, ((0,0),(PADDING,PADDING)), mode='constant')  # (B, d+2)
            # sliding windows: (B, d, KERNEL)
            xb_win = np.lib.stride_tricks.sliding_window_view(xb_pad, KERNEL, axis=1)

            # forward
            conv_out = xb_win @ W_conv.T + b_conv          # (B, d, CONV_CH)
            conv_out = conv_out.transpose(0, 2, 1)         # (B, CONV_CH, d)
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.mean(axis=2)                 # (B, CONV_CH)
            logits = pooled @ W_dense.T + b_dense          # (B, C)

            # softmax cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
            loss += L2 * (np.sum(W_conv**2) + np.sum(W_dense**2))

            # backward
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B                               # (B, C)

            grad_W_dense = pooled.T @ grad_logits + 2 * L2 * W_dense
            grad_b_dense = grad_logits.sum(axis=0)

            grad_pooled = grad_logits @ W_dense            # (B, CONV_CH)
            grad_relu = grad_pooled[:, :, np.newaxis] / d  # (B, CONV_CH, 1)
            grad_conv = grad_relu * (conv_out > 0)         # (B, CONV_CH, d)

            grad_conv_t = grad_conv.transpose(0, 2, 1)     # (B, d, CONV_CH)
            grad_W_conv = np.einsum('btf,bti->fi', grad_conv_t, xb_win) + 2 * L2 * W_conv
            grad_b_conv = grad_conv.sum(axis=(0, 2))

            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, C, CONV_CH, KERNEL, mean[d], std[d], W_conv, b_conv, W_dense, b_dense
    magic = 0x434E4E31  # "CNN1"
    out = struct.pack("<5i", magic, d, C, CONV_CH, KERNEL)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* cnn1d infer: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], CONV_CH = hd[3], KERNEL = hd[4];
    if (d != 64 || C != 2 || CONV_CH != 16 || KERNEL != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }

    /* expected file size: 20 (header) + d*4*2 (mean,std) + CONV_CH*KERNEL*4 + CONV_CH*4 + CONV_CH*C*4 + C*4 */
    long expected = 20 + (long)d * 4 * 2 + (long)CONV_CH * KERNEL * 4 + (long)CONV_CH * 4 + (long)CONV_CH * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)CONV_CH * KERNEL;
    const float *W_dense = b_conv + CONV_CH;
    const float *b_dense = W_dense + (long)CONV_CH * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool = malloc(sizeof(float) * CONV_CH);
    float *score = malloc(sizeof(float) * C);
    float x_norm[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize */
        for (int j = 0; j < d; j++) {
            float s = std[j];
            x_norm[j] = (xi[j] - mean[j]) / (s != 0.0f ? s : 1.0f);
        }

        /* conv + ReLU + global average pool */
        for (int f = 0; f < CONV_CH; f++) {
            float sum = 0.0f;
            const float *wf = W_conv + f * KERNEL;
            for (int t = 0; t < d; t++) {
                float val = 0.0f;
                if (t - 1 >= 0) val += x_norm[t - 1] * wf[0];
                val += x_norm[t] * wf[1];
                if (t + 1 < d) val += x_norm[t + 1] * wf[2];
                val += b_conv[f];
                if (val > 0.0f) sum += val;
            }
            pool[f] = sum / d;
        }

        /* dense */
        for (int c = 0; c < C; c++) {
            float s = b_dense[c];
            for (int f = 0; f < CONV_CH; f++) s += pool[f] * W_dense[f * C + c];
            score[c] = s;
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```