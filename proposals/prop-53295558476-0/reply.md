```hypothesis
Family: tinycnn (1D convolution + global average pooling + linear).
Why: The anomaly types (spike, level shift, frequency change) create local or global spectral changes in 64-sample sinusoids. A tiny 1D CNN with 8 filters of kernel 5 can learn relevant time-domain motifs (edges, oscillations) while global average pooling yields translation invariance. The whole model has ~58 parameters, so inference is a few thousand FLOPs – cheaper than the best prior (51k ins/item) and more expressive than linear.
Failure signal: dev accuracy ≤ 0.9695 (label-linear) or inference cost > 100k instructions/item.
```

```python
"""tinycnn: 1D CNN (8 filters, kernel 5) + global average pooling + linear.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only. Exports weights.bin:
  int32 magic=0x54494E59, d=64, C=2, F=8, K=5
  float32 conv_weight[F][K], conv_bias[F], fc_weight[C][F], fc_bias[C] (all little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 80
F, K = 8, 5          # filters, kernel size
PAD = K // 2         # 2 -> output length = 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):                 # uint8 [0,255] -> float32 [-1,1]
    return (x.astype(np.float32) / 255.0) * 2.0 - 1.0

def conv1d(x, w, b):              # x: (B, 64), w: (F, K), b: (F) -> (B, 64, F)
    B = x.shape[0]
    xpad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')   # (B, 68)
    out = np.zeros((B, 64, F), dtype=np.float32)
    for f in range(F):
        for t in range(64):
            out[:, t, f] = np.dot(xpad[:, t:t+K], w[f]) + b[f]
    return out

def relu(x):
    return np.maximum(x, 0)

def gap(x):                       # (B, 64, F) -> (B, F)
    return x.mean(axis=1)

def linear(x, w, b):              # x: (B, F), w: (C, F), b: (C) -> (B, C)
    return x @ w.T + b

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert card["input"]["bytes"] == 64 and card["classes"] == 2

    X = normalize(X_bytes)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # He init for conv, Xavier for fc
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w   = rng.normal(0, math.sqrt(2.0 / F), size=(2, F)).astype(np.float32)
    fc_b   = np.zeros(2, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]

            # forward
            c = conv1d(xb, conv_w, conv_b)
            h = relu(c)
            g = gap(h)
            logits = linear(g, fc_w, fc_b)
            loss, grad_logits = softmax_cross_entropy(logits, yb)

            # backward
            grad_fc_w = grad_logits.T @ g + L2 * fc_w
            grad_fc_b = grad_logits.sum(0)
            grad_g = grad_logits @ fc_w                     # (B, F)
            grad_h = grad_g[:, None, :] / 64.0              # (B, 1, F) -> broadcast to (B, 64, F)
            grad_h = grad_h * (h > 0)                       # ReLU mask
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            xpad = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')   # (B, 68)
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = np.sum(grad_h[:, :, f] * xpad[:, k:k+64]) + L2 * conv_w[f, k]
                grad_conv_b[f] = grad_h[:, :, f].sum()
            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x54494E59  # 'TINY'
    out = struct.pack("<5i", magic, 64, 2, F, K)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* tinycnn inference: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x54494E59) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_w   = p; p += C * F;
    const float *fc_b   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xpad[68], conv_out[64][8], gap_out[8], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* normalize to [-1,1] and pad */
        for (int j = 0; j < 64; j++) xpad[j + 2] = (xi[j] / 255.0f) * 2.0f - 1.0f;
        xpad[0] = xpad[1] = xpad[66] = xpad[67] = 0.0f;

        /* convolution + bias */
        for (int f = 0; f < F; f++) conv_out[0][f] = conv_b[f];
        for (int t = 0; t < 64; t++) {
            if (t) for (int f = 0; f < F; f++) conv_out[t][f] = conv_b[f];
            for (int f = 0; f < F; f++) {
                const float *w = conv_w + f * K;
                float sum = 0.0f;
                for (int kk = 0; kk < K; kk++) sum += xpad[t + kk] * w[kk];
                conv_out[t][f] += sum;
            }
        }

        /* ReLU + global average pooling */
        for (int f = 0; f < F; f++) gap_out[f] = 0.0f;
        for (int t = 0; t < 64; t++)
            for (int f = 0; f < F; f++) {
                float v = conv_out[t][f];
                gap_out[f] += (v > 0.0f ? v : 0.0f);
            }
        for (int f = 0; f < F; f++) gap_out[f] /= 64.0f;

        /* linear */
        for (int c = 0; c < C; c++) {
            logits[c] = fc_b[c];
            for (int f = 0; f < F; f++) logits[c] += gap_out[f] * fc_w[c * F + f];
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```