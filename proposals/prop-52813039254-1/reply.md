```hypothesis
Family: label-tinycnn — a tiny 1D CNN (8 filters × kernel 5, ReLU, global max-pool, linear) on per-position z-scored bytes.
Why: anomalies are local (spike, level shift, frequency change) so a small convolutional layer can detect them better than a linear model on raw bytes, while staying extremely fast (≈200 params, 64×5×8 mul-adds per item).
Failure signal: if dev accuracy ≤ label-linear, the anomalies are either not local or the linear model already captures them via position-wise normalization.
```

```python
"""label-tinycnn: tiny 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single-thread, stdlib+numpy only.
Architecture: per-position z-score → conv1d(8 filters, kernel=5, stride=1) → ReLU → global max-pool → linear(2).
Exported weights: magic 0x54434E31, d, F, K, C; float32 mean[d], std[d], W_conv[F*K], b_conv[F], W_lin[F*C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

SEED = 12345
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
FILTERS = 8
KERNEL = 5
RNG = np.random.default_rng(SEED)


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

    # per-position z-score on all training data
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = ((Xf - mean) / std).astype(np.float32)  # (n, d)

    # He init for conv (ReLU), Xavier for linear
    W_conv = (RNG.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL))).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_lin = (RNG.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # sliding window view for convolution
    from numpy.lib.stride_tricks import sliding_window_view

    def forward(Z):
        # Z: (B, d)
        windows = sliding_window_view(Z, window_shape=KERNEL, axis=1)  # (B, d-K+1, K)
        conv = np.einsum('bij,fj->bif', windows, W_conv) + b_conv      # (B, L, F)
        relu = np.maximum(conv, 0)
        pooled = np.max(relu, axis=1)                                 # (B, F)
        logits = pooled @ W_lin + b_lin                               # (B, C)
        return logits, pooled, relu, windows

    def loss_grad(logits, yy):
        # softmax cross-entropy gradient w.r.t logits
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(EPOCHS):
        order = RNG.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Z, yy = Xn[idx], y[idx]
            logits, pooled, relu, windows = forward(Z)
            g_logits = loss_grad(logits, yy)  # (B, C)

            # backprop
            g_W_lin = pooled.T @ g_logits + L2 * W_lin
            g_b_lin = g_logits.sum(axis=0)
            g_pooled = g_logits @ W_lin.T                          # (B, F)

            g_relu = np.zeros_like(relu)
            # max-pool gradient: route to argmax positions
            argmax = np.argmax(relu, axis=1)  # (B, F)
            for b in range(Z.shape[0]):
                for f in range(FILTERS):
                    g_relu[b, argmax[b, f], f] = g_pooled[b, f]

            g_conv = g_relu * (relu > 0)  # ReLU grad
            # conv weight grad: windows (B, L, K) and g_conv (B, L, F)
            g_W_conv = np.einsum('bij,bif->fj', windows, g_conv) + L2 * W_conv
            g_b_conv = g_conv.sum(axis=(0, 1))

            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0/1). */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + (long)(d + d + F*K + F + F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std  = mean + d;
    const float *Wc   = std + d;
    const float *bc   = Wc + F*K;
    const float *Wl   = bc + F;
    const float *bl   = Wl + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float zn[64];
    float conv[60][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) zn[j] = (xi[j] - mean[j]) / std[j];

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = Wc + f*K;
            float bf = bc[f];
            for (int t = 0; t <= d - K; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) sum += zn[t+kk] * wf[kk];
                conv[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max-pool
        for (int f = 0; f < F; f++) {
            float mx = conv[0][f];
            for (int t = 1; t <= d - K; t++) if (conv[t][f] > mx) mx = conv[t][f];
            pooled[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * Wl[f*C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```