```hypothesis
Family: label-cnn1d (1D convolution + global pooling + linear).
Why: The anomaly types (spike, level shift, frequency change) are local temporal patterns in a 64‑step sequence. A small 1D CNN with a few filters can learn shift‑invariant detectors for these patterns, while global average pooling aggregates evidence across time. This should outperform a linear model on raw bytes at similar inference cost (only ~258 float parameters, ~1k FLOPs/item).
Failure signal: If dev accuracy does not exceed label‑linear by >0.5 pp, the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN (16 filters, kernel 5) + global avg pool + linear for 64‑byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
F = 16          # number of conv filters
K = 5           # kernel size (odd)
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
SEED = 1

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
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position normalization (float64 for stability)
    rng = np.random.default_rng(SEED)
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    Xn = (X.astype(np.float64) - mean) / std   # (n, d)

    # Parameters
    # conv_W: (F, K), conv_b: (F,)
    # fc_W: (F, C), fc_b: (C,)
    scale = math.sqrt(6.0 / K)
    conv_W = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    scale2 = math.sqrt(6.0 / F)
    fc_W = (rng.uniform(-1, 1, (F, C)) * scale2).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, fc_W, fc_b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Helpers
    def conv1d(x):   # x: (B, d) -> (B, d, F)
        B = x.shape[0]
        pad = K // 2
        xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
        out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            w = conv_W[f]
            for i in range(d):
                out[:, i, f] = (xp[:, i:i+K] @ w) + conv_b[f]
        return out

    def forward(x):
        h = conv1d(x)                 # (B, d, F)
        h = np.maximum(h, 0)          # ReLU
        h = h.mean(axis=1)            # global avg pool -> (B, F)
        logits = h @ fc_W + fc_b      # (B, C)
        return logits, h

    def loss_grad(logits, y):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return (probs / B).astype(np.float32)   # dL/dlogits

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xn[idx].astype(np.float32)
            yb = y[idx]

            logits, h = forward(xb)
            g_logits = loss_grad(logits, yb)        # (B, C)

            # Backprop
            g_fc_W = h.T @ g_logits + L2 * fc_W
            g_fc_b = g_logits.sum(axis=0)
            g_h = g_logits @ fc_W.T                 # (B, F)

            g_h_relu = g_h * (h > 0)                # Actually h is after pool, need pre-pool grad
            # We need gradient wrt conv output before pooling and ReLU.
            # Let's recompute conv output for this batch to get pre-pool activations.
            conv_out = conv1d(xb)                   # (B, d, F)
            relu_mask = (conv_out > 0).astype(np.float32)
            # Gradient after pooling: g_h_relu shape (B, F). Pooling was mean over d.
            # So gradient wrt each time step is g_h_relu / d.
            g_conv = (g_h_relu[:, None, :] / d) * relu_mask   # (B, d, F)

            # Conv gradients
            g_conv_W = np.zeros_like(conv_W)
            g_conv_b = np.zeros_like(conv_b)
            pad = K // 2
            xp = np.pad(xb, ((0,0),(pad,pad)), mode='constant')
            for f in range(F):
                for i in range(d):
                    # xp[:, i:i+K] shape (B, K), g_conv[:, i, f] shape (B,)
                    g_conv_W[f] += (xp[:, i:i+K].T @ g_conv[:, i, f])
                g_conv_b[f] = g_conv[:, :, f].sum()
            g_conv_W += L2 * conv_W

            grads = [g_conv_W, g_conv_b, g_fc_W, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic: 0x434E4E31 ('CNN1')
    # int32: d, C, F, K
    # float32: mean[d], std[d], conv_W[F*K], conv_b[F], fc_W[F*C], fc_b[C]
    header = struct.pack("<5i", 0x434E4E31, d, C, F, K)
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
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 16 || K != 5) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    size_t expected = 20 + 4L * (d + d + F*K + F + F*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_W = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *fc_W = ptr; ptr += F * C;
    const float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv1D with padding=2, stride=1
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) acc += xn[idx] * w[kk];
                }
                conv_out[t * F + f] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pool[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * fc_W[f * C + c];
            logits[c] = acc;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```