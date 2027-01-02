```hypothesis
Family: label-cnn1d (1D convolutional network with global max pooling).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small 1D CNN can capture via shared filters, while a linear model only sees per-position statistics. The CNN adds minimal parameters (shared weights) and inference cost (a few hundred multiply-adds per item).
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5% (absolute), the CNN's inductive bias is not helping or the model is underfitting.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score -> Conv1D (F filters, K kernel, stride 1, padding same) -> ReLU
              -> Global max pool over time -> Linear (F -> C) -> softmax.
Exported weights: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K = 16, 5          # 16 filters, kernel size 5
PAD = K // 2          # same padding

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, k):     # x: (n, d) -> (n, d, k) with zero padding
    n, d = x.shape
    col = np.zeros((n, d, k), dtype=np.float32)
    for i in range(d):
        lo, hi = i - PAD, i + PAD + 1
        if lo < 0:
            col[:, i, -lo:] = x[:, :hi]
        elif hi > d:
            col[:, i, :d-lo] = x[:, lo:]
        else:
            col[:, i, :] = x[:, lo:hi]
    return col

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]; C = card["classes"]
    rng = np.random.default_rng(SEED)

    # per-position normalization
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0); std[std == 0] = 1.0
    X_norm = (X - mean) / std

    # im2col for convolution
    X_col = im2col(X_norm, K)                    # (n, d, K)
    n = X_col.shape[0]

    # initialize weights
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin  = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin  = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_col = X_col[idx]                   # (b, d, K)
            yy = y[idx]
            b = len(yy)

            # forward
            conv = np.einsum('bdk,fk->bdf', x_col, W_conv) + b_conv   # (b, d, F)
            relu = np.maximum(conv, 0)
            pool = relu.max(axis=1)                                    # (b, F)
            logits = pool @ W_lin + b_lin                              # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b                                     # (b, C)

            # backward
            grad_pool = grad_logits @ W_lin.T                           # (b, F)
            grad_relu = grad_pool[:, None, :] * (conv > 0)              # (b, d, F)
            grad_W_conv = np.einsum('bdk,bdf->fk', x_col, grad_relu) + L2 * W_conv
            grad_b_conv = grad_relu.sum(axis=(0,1))
            grad_W_lin = pool.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x434E4E31
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int PAD = K / 2;
    long expected = 20L + 4L * (2L*d + (long)F*K + F + (long)F*C + C);
    if (C < 1 || C > 256 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin  = b_conv + F;
    const float *b_lin  = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + (long)f * K;
            float bf = b_conv[f];
            for (int j = 0; j < d; j++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j - PAD + kk;
                    if (idx >= 0 && idx < d) sum += norm[idx] * wf[kk];
                }
                conv_out[(long)j * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[(long)j * F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_lin[(long)f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```