```hypothesis
Family: anocnn — a tiny 1D CNN with per-position z-scoring, a single convolutional layer (kernel=3, 16 filters, ReLU), global max-pooling, and a linear head. The anomalies (spike, level shift, frequency change) are local or global deviations from a noisy sinusoid; a small CNN can learn translation-invariant detectors for these patterns while remaining extremely fast at inference. If dev accuracy does not exceed label-linear (≈0.9695), the hypothesis that local convolutional features help is false for this quantization/scale.
```

```python
"""anocnn: tiny 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x434E4F41 ('ANOC'), d, kernel, filters, C
  float32 mean[d], std[d]
  float32 conv_w[filters][kernel], conv_b[filters]
  float32 fc_w[filters][C], fc_b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
KERNEL = 3
FILTERS = 16
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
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
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position z-scoring
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = (X.astype(np.float32) - mean) / std   # (n, d)

    # parameters
    conv_w = (RNG.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    fc_w   = (RNG.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    fc_b   = np.zeros(C, np.float32)

    # Adam state
    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # precompute im2col indices for convolution
    T = d - KERNEL + 1  # 62
    col_idx = np.arange(KERNEL)[None, :] + np.arange(T)[:, None]   # (T, K)

    def forward(Xb):
        # Xb: (B, d)
        B = Xb.shape[0]
        # im2col -> (B, T, K)
        Xcol = Xb[:, col_idx]
        # conv: (B, T, K) @ (K, F) -> (B, T, F)  + bias
        conv_out = Xcol @ conv_w.T + conv_b        # (B, T, F)
        conv_out = np.maximum(conv_out, 0)         # ReLU
        # global max pooling over T
        pooled = conv_out.max(axis=1)              # (B, F)
        # linear
        logits = pooled @ fc_w + fc_b              # (B, C)
        return Xcol, conv_out, pooled, logits

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B   # (B, C)

    for _ in range(EPOCHS):
        order = RNG.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = Xn[idx], y[idx]
            B = len(yb)

            # forward
            Xcol, conv_out, pooled, logits = forward(Xb)

            # backward
            g_logits = loss_grad(logits, yb)                 # (B, C)
            g_fc_w = pooled.T @ g_logits + L2 * fc_w         # (F, C)
            g_fc_b = g_logits.sum(axis=0)                    # (C,)
            g_pooled = g_logits @ fc_w.T                     # (B, F)

            # max-pooling backward: route gradient to max positions
            g_conv_out = np.zeros_like(conv_out)
            max_idx = conv_out.argmax(axis=1)                # (B, F)
            for b in range(B):
                g_conv_out[b, max_idx[b], np.arange(FILTERS)] = g_pooled[b]

            # ReLU mask
            g_conv_out[conv_out <= 0] = 0

            # convolution backward
            # g_conv_out: (B, T, F) -> g_conv_w: (F, K), g_conv_b: (F,)
            g_conv_b = g_conv_out.sum(axis=(0,1))
            # Xcol: (B, T, K), g_conv_out: (B, T, F) -> g_conv_w[f,k] = sum_{b,t} Xcol[b,t,k] * g_conv_out[b,t,f]
            g_conv_w = np.einsum('btk,btf->fk', Xcol, g_conv_out) + L2 * conv_w

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x434E4F41  # 'ANOC'
    header = struct.pack("<5i", magic, d, KERNEL, FILTERS, C)
    body = (mean.tobytes() + std.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* anocnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (uint8). Output record: 1 byte (class 0/1).
 * Weights layout (little-endian):
 *   int32 magic=0x434E4F41, d, kernel, filters, C
 *   float32 mean[d], std[d]
 *   float32 conv_w[filters][kernel], conv_b[filters]
 *   float32 fc_w[filters][C], fc_b[C] */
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
    if (nw < 20 || hd[0] != 0x434E4F41) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], kernel = hd[2], filters = hd[3], C = hd[4];
    if (d != 64 || kernel != 3 || filters != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + (long)(d + d + filters*kernel + filters + filters*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)filters * kernel;
    const float *fc_w   = conv_b + filters;
    const float *fc_b   = fc_w + (long)filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *conv_out = malloc((d - kernel + 1) * filters * sizeof(float));
    float *pooled = malloc(filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int T = d - kernel + 1;  // 62
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];

        // convolution + ReLU
        for (int f = 0; f < filters; f++) {
            const float *w = conv_w + f * kernel;
            float b = conv_b[f];
            for (int t = 0; t < T; t++) {
                float sum = b;
                for (int kk = 0; kk < kernel; kk++) sum += xnorm[t + kk] * w[kk];
                conv_out[t * filters + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pooling
        for (int f = 0; f < filters; f++) {
            float mx = -1e30f;
            for (int t = 0; t < T; t++) {
                float v = conv_out[t * filters + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) logits[c] = fc_b[c];
        for (int f = 0; f < filters; f++) {
            const float *w = fc_w + f * C;
            float pv = pooled[f];
            for (int c = 0; c < C; c++) logits[c] += pv * w[c];
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```