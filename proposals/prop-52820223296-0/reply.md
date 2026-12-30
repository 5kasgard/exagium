```hypothesis
Family: label-conv1d. A 1D CNN with 8 filters of kernel size 3, ReLU, global max pooling, and a linear head. The temporal structure of anomalies (spikes, level shifts, frequency changes) creates local patterns that convolution can capture better than a linear model. If dev accuracy does not exceed label-linear by at least 1%, the convolution adds no value for this task.
```
```python
"""label-conv1d: 1D convolutional network for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score normalization -> Conv1D(8 filters, kernel=3, padding=same) -> ReLU -> GlobalMaxPool -> Linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=50.
Weights format (little-endian):
  magic(0x434F4E31), d=64, F=8, K=3, C=2 (5 int32)
  mean[d], std[d] (float32)
  conv_w[F*K], conv_b[F] (float32)
  fc_w[F*C], fc_b[C] (float32)"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
F = 8          # number of filters
K = 3          # kernel size
C = 2          # classes

rng = np.random.default_rng(SEED)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std

    # parameters
    conv_w = rng.normal(0, math.sqrt(2.0 / (K * 1)), (F, K)).astype(np.float32)  # He init for ReLU
    conv_b = np.zeros(F, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # pre-allocate padded input for batch
    pad = K // 2  # 1
    L = d
    Lp = L + 2 * pad

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, L)
            yy = y[idx]
            B = x.shape[0]

            # pad
            xp = np.zeros((B, Lp), np.float32)
            xp[:, pad:pad+L] = x

            # forward conv
            conv_out = np.zeros((B, L, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += xp[:, k:k+L] * conv_w[f, k]
                conv_out[:, :, f] += conv_b[f]
            # ReLU
            h = np.maximum(conv_out, 0)
            # global max pool
            pooled = h.max(axis=1)          # (B, F)
            argmax = h.argmax(axis=1)       # (B, F)
            # linear
            logits = pooled @ fc_w + fc_b   # (B, C)
            # softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient
            d_logits = probs
            d_logits[np.arange(B), yy] -= 1.0
            d_logits /= B

            # backward linear
            d_fc_w = pooled.T @ d_logits
            d_fc_b = d_logits.sum(axis=0)
            d_pooled = d_logits @ fc_w.T

            # backward max pool
            d_h = np.zeros_like(h)
            for b in range(B):
                for f in range(F):
                    d_h[b, argmax[b, f], f] = d_pooled[b, f]

            # backward ReLU
            d_conv = d_h * (conv_out > 0)

            # backward conv
            d_conv_w = np.zeros_like(conv_w)
            d_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    d_conv_w[f, k] = (xp[:, k:k+L] * d_conv[:, :, f]).sum()
                d_conv_b[f] = d_conv[:, :, f].sum()

            grads = [d_conv_w, d_conv_b, d_fc_w, d_fc_b]

            # Adam update with L2
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                g = g + L2 * p
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    magic = 0x434F4E31  # "CON1"
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 20 + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *xp = malloc((d + 2) * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }
        // pad (K=3, pad=1)
        xp[0] = 0.0f;
        memcpy(xp + 1, xn, d * sizeof(float));
        xp[d + 1] = 0.0f;

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += xp[t + kk] * conv_w[f * K + kk];
                }
                float h = sum > 0.0f ? sum : 0.0f;
                conv_out[t * F + f] = h;
                if (h > max_val) max_val = h;
            }
            pooled[f] = max_val;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * fc_w[f * C + c];
            }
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