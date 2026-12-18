```hypothesis
Family label-cnn1d: a tiny 1D CNN (8 filters, kernel 5, global average pooling, dense to 2 classes) with per-position input normalization. The convolutional layer detects local anomalies (spikes, level shifts, frequency changes) that a linear model misses, while the whole model stays under 70 parameters for extremely fast inference. If dev accuracy does not beat label-linear by ≥1% or inference cost exceeds 2× label-linear, the family does not justify its complexity.
```
```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  int32 magic=0x434E4E31 ('CNN1'), d, C, F, K
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 dense_w[F][C], dense_b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 5          # filters, kernel size


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X.astype(np.float32) - mean) / std)[..., None]   # (n, d, 1)

    rng = np.random.default_rng(SEED)
    # He initialization
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    dense_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (B, d, 1)
        B = x.shape[0]
        # convolution with padding='same' (zero pad)
        pad = K // 2
        xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode='constant')
        # sliding window view: (B, d, K)
        windows = np.lib.stride_tricks.sliding_window_view(xp, K, axis=1).squeeze(-1)
        # (B, d, F) = (B, d, K) @ (F, K)^T
        conv_out = windows @ conv_w.T + conv_b
        relu = np.maximum(conv_out, 0)
        # global average pooling
        pooled = relu.mean(axis=1)                 # (B, F)
        logits = pooled @ dense_w + dense_b        # (B, C)
        return logits, pooled, relu, windows

    def loss_grad(logits, y):
        B = logits.shape[0]
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs.astype(np.float32) / B

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, relu, windows = forward(xb)
            g = loss_grad(logits, yb)                    # (B, C)

            # dense gradients
            g_dense_w = pooled.T @ g + L2 * dense_w
            g_dense_b = g.sum(axis=0)

            # backprop through pooling
            g_pooled = g @ dense_w.T                      # (B, F)
            g_relu = g_pooled[:, None, :] / d             # (B, 1, F) broadcast to (B, d, F)

            # ReLU mask
            g_relu *= (relu > 0).astype(np.float32)

            # convolution gradients
            # g_conv_w: (F, K) = sum_B sum_d g_relu[b, d, f] * windows[b, d, k]
            g_conv_w = np.einsum('bdf,bdk->fk', g_relu, windows) + L2 * conv_w
            g_conv_b = g_relu.sum(axis=(0, 1))

            grads = [g_conv_w, g_conv_b, g_dense_w, g_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31
    hdr = struct.pack("<5i", magic, d, C, F, K)
    body = (mean.tobytes() + std.tobytes() +
            conv_w.tobytes() + conv_b.tobytes() +
            dense_w.tobytes() + dense_b.tobytes())
    open(sys.argv[4], "wb").write(hdr + body)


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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 4 * 2          /* mean, std */
        + (size_t)F * K * 4          /* conv_w */
        + (size_t)F * 4              /* conv_b */
        + (size_t)F * C * 4          /* dense_w */
        + (size_t)C * 4;             /* dense_b */
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *dense_w = p; p += F * C;
    const float *dense_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inp = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize */
        for (int j = 0; j < d; j++)
            inp[j] = (xi[j] - mean[j]) / std[j];

        /* convolution with zero padding (same) */
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d)
                        sum += inp[idx] * conv_w[f * K + kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        /* global average pooling */
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / d;
        }

        /* dense */
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * dense_w[f * C + c];
            logits[c] = sum;
        }

        /* argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```