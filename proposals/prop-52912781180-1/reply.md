```hypothesis
The anomaly detection task involves temporal patterns (spikes, level shifts, frequency changes) that a linear model on independent bytes cannot capture well. A small 1D convolutional network with global max pooling can detect local anomalies (spikes) and global shifts (via pooling) with very few parameters, improving accuracy over linear model while keeping inference cost low (only a few hundred multiply-adds per item).
```

```python
"""label-tcn1: Tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-byte z-scoring (like label-linear) -> Conv1d(1, 8, kernel=3, padding=1) -> ReLU
-> GlobalMaxPool -> Linear(8, 2). Trained with Adam, cross-entropy, deterministic seed.
Weights format: magic 0x54434E31, int32 d,C,F,K; float32 mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[C][F], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
F = 8          # number of filters
K = 3          # kernel size
PADDING = 1    # padding to keep length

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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2 and F == 8 and K == 3

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-feature z-scoring
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)  # (n, d)

    # Initialize weights
    # conv_w: (F, K)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # lin_w: (C, F)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (C, F))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # pad
        x_pad = np.pad(x, ((0,0), (PADDING, PADDING)), mode='constant')  # (B, d+2)
        # conv: for each filter, slide over d positions
        conv_out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += x_pad[:, k:k+d] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        # ReLU
        h = np.maximum(conv_out, 0)
        # global max pool over time
        pooled = h.max(axis=1)  # (B, F)
        # linear
        logits = pooled @ lin_w.T + lin_b  # (B, C)
        return logits, pooled, h, conv_out

    def loss_grad(logits, y):
        # cross-entropy gradient w.r.t logits
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B  # (B, C)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_norm[idx]
            yb = y[idx]
            logits, pooled, h, conv_out = forward(xb)
            g_logits = loss_grad(logits, yb)  # (B, C)

            # linear grad
            g_lin_w = g_logits.T @ pooled + L2 * lin_w  # (C, F)
            g_lin_b = g_logits.sum(axis=0)              # (C,)
            g_pooled = g_logits @ lin_w                 # (B, F)

            # pool grad (max pool)
            g_h = np.zeros_like(h)
            # for each batch and filter, find max position
            max_pos = np.argmax(h, axis=1)  # (B, F)
            for b in range(BATCH):
                for f in range(F):
                    g_h[b, max_pos[b, f], f] = g_pooled[b, f]

            # ReLU grad
            g_conv_out = g_h * (conv_out > 0)

            # conv grad
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    g_conv_w[f, k] = np.sum(g_conv_out[:, :, f] * x_pad[:, k:k+d]) + L2 * conv_w[f, k]
                g_conv_b[f] = np.sum(g_conv_out[:, :, f])

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, C, F, K
    header = struct.pack("<5i", 0x54434E31, d, C, F, K)
    # mean[d], std[d]
    body = mean.tobytes() + std.tobytes()
    # conv_w[F][K], conv_b[F]
    body += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    # lin_w[C][F], lin_b[C]
    body += lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one byte class (0/1). */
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
    if (hd[0] != 0x54434E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2*d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F*K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + C*F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *padded = malloc((d + 2) * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // pad with zeros
        padded[0] = 0.0f;
        memcpy(padded + 1, x_norm, d * sizeof(float));
        padded[d + 1] = 0.0f;
        // conv + ReLU
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += padded[t + kk] * conv_w[f * K + kk];
                }
                float relu = sum > 0 ? sum : 0;
                conv_out[t * F + f] = relu;
                if (relu > max_val) max_val = relu;
            }
            pooled[f] = max_val;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * lin_w[c * F + f];
            }
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```