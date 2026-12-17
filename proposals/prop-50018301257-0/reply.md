```hypothesis
Family: label-cnn1d (1D convolutional network with global average pooling).
Why: The anomaly patterns (spike, level shift, frequency change) are local temporal distortions in a 64-sample sinusoid. A small 1D CNN can learn translation-invariant filters that detect these patterns better than per-position linear weights, while staying extremely lightweight (≈1k weights, <10k FLOPs/item).
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5% (absolute) or if CPU cost per item exceeds 2× label-linear, the family is not justified for this task.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy+stdlib only.
Architecture: input 64×1 → Conv1D(16 filters, kernel=5, pad=2) → ReLU → GlobalAvgPool → Linear(2).
Exported as flat binary: magic, dims, mean[64], std[64], conv_w[16,5], conv_b[16], lin_w[2,16], lin_b[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
FILTERS, KERNEL, LR, L2, BATCH, EPOCHS, SEED = 16, 5, 3e-3, 1e-4, 64, 50, 1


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
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position z-scoring (same as label-linear)
    mean = X.mean(axis=0, dtype=np.float64)
    std = X.std(axis=0, dtype=np.float64)
    std[std == 0] = 1.0
    Xn = ((X - mean) / std).astype(np.float32)  # (n, 64)

    # Initialize weights (He for ReLU)
    W_conv = (rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL)).astype(np.float32))
    b_conv = np.zeros(FILTERS, np.float32)
    W_lin = (rng.normal(0, math.sqrt(2.0 / FILTERS), (C, FILTERS)).astype(np.float32))
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute padded windows for fast convolution: (n, 64, 5)
    pad = KERNEL // 2
    Xpad = np.pad(Xn, ((0, 0), (pad, pad)), mode='constant')
    windows = np.lib.stride_tricks.sliding_window_view(Xpad, KERNEL, axis=1)  # (n, 64, 5)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = windows[idx]          # (b, 64, 5)
            yy = y[idx]               # (b,)

            # Forward
            conv = np.einsum('bti,fi->btf', x, W_conv) + b_conv   # (b, 64, F)
            relu = np.maximum(conv, 0)
            pool = relu.mean(axis=1)                              # (b, F)
            logits = pool @ W_lin.T + b_lin                       # (b, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)    # (b, C)

            # Backward linear
            grad_W_lin = grad_logits.T @ pool + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin                       # (b, F)

            # Backward pool (average)
            grad_relu = grad_pool[:, None, :] / 64.0              # (b, 1, F) -> broadcast to (b, 64, F)

            # Backward ReLU
            grad_conv = grad_relu * (conv > 0)

            # Backward conv
            grad_W_conv = np.einsum('bti,btf->fi', x, grad_conv) + L2 * W_conv
            grad_b_conv = grad_conv.sum(axis=(0, 1))

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    magic = 0x434E4E31  # 'CNN1'
    blob = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
    blob += mean.astype("<f4").tobytes()
    blob += std.astype("<f4").tobytes()
    blob += W_conv.astype("<f4").tobytes()
    blob += b_conv.astype("<f4").tobytes()
    blob += W_lin.astype("<f4").tobytes()
    blob += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + (long)(d + d + F * K + F + C * F + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std  = mean + d;
    const float *Wc   = std + d;
    const float *bc   = Wc + F * K;
    const float *Wl   = bc + F;
    const float *bl   = Wl + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64], conv[64][16], pool[16], logits[2];
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = Wc + f * K;
            float bf = bc[f];
            for (int t = 0; t < d; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) sum += xn[idx] * wf[kk];
                }
                conv[t][f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv[t][f];
            pool[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int f = 0; f < F; f++) sum += pool[f] * Wl[c * F + f];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```