```hypothesis
Propose a tiny 1D CNN family "anocnn": one convolutional layer (16 filters, kernel=3, padding=1) → ReLU → global average pooling → linear (2 classes). The 64-sample windows are quantized noisy sinusoids; anomalies are local (spike), sustained (level shift) or spectral (frequency change). A small CNN with global pooling captures these patterns with shift-invariance and only 98 parameters. It should exceed label-linear's 0.9695 dev accuracy at very low CPU cost. If dev accuracy ≤ 0.9695, the hypothesis fails.
```

```python
"""anocnn: tiny 1D CNN for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single-thread, stdlib+numpy only.
Architecture: input 64×1 → Conv1d(16 filters, kernel=3, padding=1) → ReLU → GlobalAvgPool → Linear(2).
Weights file: magic 0x414E4F43, d, F, K, C; float32 mean[64], std[64], conv_W[F*K], conv_b[F], fc_W[F*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 12345
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 30
F, K, C = 16, 3, 2  # filters, kernel, classes
L = 64              # input length (fixed by card)

rng = np.random.default_rng(SEED)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kernel, padding):  # x: (B, L) -> (B*L, kernel)
    B, L = x.shape
    x_pad = np.pad(x, ((0, 0), (padding, padding)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, kernel, axis=1)  # (B, L, kernel)
    return cols.reshape(B * L, kernel)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == L
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, L)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-time-step normalization on full training set
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0) + 1e-6
    Xn = (Xf - mean) / std  # (n, L)

    # initialize weights
    conv_W = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, L)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # forward
            col = im2col(x, K, 1)                 # (B*L, K)
            conv_out = col @ conv_W.T + conv_b    # (B*L, F)
            conv_out = conv_out.reshape(B, L, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)      # (B, F)
            logits = pool_out @ fc_W + fc_b       # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B               # (B, C)

            # backward
            grad_fc_W = pool_out.T @ grad_logits + L2 * fc_W
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_W.T      # (B, F)
            grad_relu = grad_pool[:, None, :] / L  # (B, 1, F) broadcast to (B, L, F)
            grad_relu = grad_relu * (conv_out > 0) # ReLU mask
            grad_relu_flat = grad_relu.reshape(B * L, F)
            grad_conv_W = grad_relu_flat.T @ col + L2 * conv_W
            grad_conv_b = grad_relu_flat.sum(axis=0)

            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x414E4F43  # "ANOC"
    header = struct.pack("<5i", magic, L, F, K, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_W.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_W.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* anocnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wb;
    if (nw < 20 || hdr[0] != 0x414E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int L = hdr[1], F = hdr[2], K = hdr[3], C = hdr[4];
    if (L != 64 || F != 16 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)L*2*4 + (size_t)F*K*4 + (size_t)F*4 + (size_t)F*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std  = mean + L;
    const float *conv_W = std + L;
    const float *conv_b = conv_W + (size_t)F * K;
    const float *fc_W = conv_b + F;
    const float *fc_b = fc_W + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float x_norm[64];
    float pool[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        for (int j = 0; j < L; j++)
            x_norm[j] = (xi[j] - mean[j]) / std[j];

        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < L; p++) {
                float val = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - 1;            // padding=1
                    if (idx >= 0 && idx < L)
                        val += x_norm[idx] * conv_W[f*K + kk];
                }
                if (val < 0) val = 0.0f;             // ReLU
                sum += val;
            }
            pool[f] = sum / L;                        // global average pooling
        }

        logits[0] = fc_b[0]; logits[1] = fc_b[1];
        for (int f = 0; f < F; f++) {
            logits[0] += pool[f] * fc_W[f*C + 0];
            logits[1] += pool[f] * fc_W[f*C + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```