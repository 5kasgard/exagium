```hypothesis
Family: label-conv1d (tiny 1D CNN: 4 filters × kernel 3 → ReLU → global average pooling → linear).
Why: Anomalies (spikes, level shifts, frequency changes) are local or global temporal patterns; a small convolutional layer captures them efficiently with far fewer parameters than a full linear layer on 64 bytes. The model is extremely lightweight (~150 params) so CPU cost per item stays minimal.
Failure signal: If dev accuracy does not exceed label-linear (which uses per-position linear features) or if training becomes unstable (e.g., NaNs, divergence), the hypothesis is invalid.
```

```python
"""label-conv1d: tiny 1D CNN for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score → conv1d(4 filters, kernel 3, no padding) → ReLU
→ global average pooling → linear(2) → softmax.
Weights format (little-endian):
  int32 magic=0x434F4E56 ('CONV'), d=64, C=2, F=4, K=3
  float32 mean[64], std[64]
  float32 conv_w[F][K], conv_b[F]
  float32 lin_w[C][F], lin_b[C]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
F = 4          # number of filters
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


def softmax_cross_entropy_grad(logits, y):
    """Return gradient of loss w.r.t. logits (B, C)."""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position normalization (fixed, not learned)
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = ((Xf - mean) / std).astype(np.float32)   # (n, 64)

    # Initialize parameters
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w  = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b  = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute convolution indices for speed
    P = d - K + 1          # 62 output positions
    conv_idx = np.arange(K)[None, :] + np.arange(P)[:, None]   # (P, K)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, 64)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Forward
            # conv: (B, F, P)
            conv_out = np.zeros((B, F, P), np.float32)
            for f in range(F):
                conv_out[:, f, :] = x[:, conv_idx] @ conv_w[f] + conv_b[f]
            relu_out = np.maximum(conv_out, 0.0)
            pool_out = relu_out.mean(axis=2)           # (B, F)
            logits = pool_out @ lin_w.T + lin_b        # (B, C)

            # Backward
            g_logits = softmax_cross_entropy_grad(logits, yy)   # (B, C)

            g_lin_w = g_logits.T @ pool_out + L2 * lin_w
            g_lin_b = g_logits.sum(axis=0)

            g_pool = g_logits @ lin_w                        # (B, F)
            g_relu = g_pool[:, :, None] / P                  # (B, F, P)
            g_relu[relu_out == 0] = 0.0

            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                # g_conv_w[f, k] = sum_{b,p} g_relu[b,f,p] * x[b, p+k]
                g_conv_w[f] = g_relu[:, f, :].T @ x[:, conv_idx] + L2 * conv_w[f]
                g_conv_b[f] = g_relu[:, f, :].sum()

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, C, F, K)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 4 || K != 3) { fprintf(stderr, "bad dims\n"); return 3; }
    int P = d - K + 1;                     // 62
    long expected = 20 + (long)d * 2 * 4 + (long)F * K * 4 + (long)F * 4 + (long)C * F * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w  = conv_b + F;
    const float *lin_b  = lin_w  + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float xnorm[64];
    float conv_out[4][62];
    float pool_out[4];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int p = 0; p < P; p++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += xnorm[p + kk] * w[kk];
                conv_out[f][p] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < P; p++) sum += conv_out[f][p];
            pool_out[f] = sum / P;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * lin_w[c * F + f];
            logits[c] = sum;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```