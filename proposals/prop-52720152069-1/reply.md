```hypothesis
Family: label-cnn1d (1D convolution on per-position normalized bytes).  
Why: The anomaly types (spike, level shift, frequency change) are temporal patterns that a linear per-position model cannot capture. A small 1D CNN with shared filters across time can detect local shape changes while staying extremely lightweight (≈200 parameters).  
Failure signal: If dev accuracy ≤ 0.9695 (label-linear) or instructions/item exceed 10k, the convolution adds cost without sufficient gain.
```

```python
"""label-cnn1d: 1D CNN on per-position z-scored bytes.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> 1D conv (kernel 5, 16 filters, same padding) -> ReLU
              -> global average pool -> linear (2 classes)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
KERNEL = 5
C_OUT = 16
PAD = KERNEL // 2  # same padding
EPS = 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position z-score statistics on full training set
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0) + EPS
    Xz = (Xf - mean) / std  # (n, 64)

    # Model parameters
    # conv_weight: (C_OUT, KERNEL), conv_bias: (C_OUT,)
    # linear_weight: (C_OUT, C), linear_bias: (C,)
    conv_w = (rng.uniform(-1, 1, (C_OUT, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(C_OUT, np.float32)
    lin_w = (rng.uniform(-1, 1, (C_OUT, C)) * math.sqrt(6.0 / C_OUT)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Z):  # Z: (B, 64)
        B = Z.shape[0]
        # Pad
        Zpad = np.pad(Z, ((0,0),(PAD,PAD)), mode='constant')  # (B, 64+2*pad)
        # Convolution
        conv_out = np.zeros((B, d, C_OUT), np.float32)
        for i in range(d):
            window = Zpad[:, i:i+KERNEL]  # (B, KERNEL)
            conv_out[:, i, :] = window @ conv_w.T + conv_b
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global average pool
        pooled = conv_out.mean(axis=1)  # (B, C_OUT)
        # Linear
        logits = pooled @ lin_w + lin_b  # (B, C)
        return logits, conv_out, pooled

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Z, yy = Xz[idx], y[idx]
            logits, conv_out, pooled = forward(Z)
            g = softmax_grad(logits, yy)  # (B, C)

            # Linear gradients
            grad_lin_w = pooled.T @ g + L2 * lin_w
            grad_lin_b = g.sum(axis=0)
            grad_pooled = g @ lin_w.T  # (B, C_OUT)

            # ReLU mask
            grad_conv = grad_pooled[:, None, :] / d  # (B, 1, C_OUT)
            grad_conv *= (conv_out > 0)

            # Conv gradients
            Zpad = np.pad(Z, ((0,0),(PAD,PAD)), mode='constant')
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for i in range(d):
                window = Zpad[:, i:i+KERNEL]  # (B, KERNEL)
                grad_conv_w += (grad_conv[:, i, :].T @ window).astype(np.float32)
                grad_conv_b += grad_conv[:, i, :].sum(axis=0)
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Final forward on all data to get mean/std for inference (already have)
    # Pack weights: magic, d, KERNEL, C_OUT, C, mean[64], std[64], conv_w, conv_b, lin_w, lin_b
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, KERNEL, C_OUT, C)
    body = (mean.astype("<f4").tobytes() + std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1). */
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
    int d = hd[1], K = hd[2], C_OUT = hd[3], C = hd[4];
    int PAD = K / 2;
    if (d != 64 || C != 2 || K != 5 || C_OUT != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)(d + d + C_OUT*K + C_OUT + C_OUT*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += C_OUT * K;
    const float *conv_b = ptr; ptr += C_OUT;
    const float *lin_w  = ptr; ptr += C_OUT * C;
    const float *lin_b  = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *Z = malloc(d * sizeof(float));
    float *Zpad = malloc((d + 2*PAD) * sizeof(float));
    float *conv_out = malloc(d * C_OUT * sizeof(float));
    float *pooled = malloc(C_OUT * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) Z[j] = (xi[j] - mean[j]) / std[j];

        // Pad
        memset(Zpad, 0, (d + 2*PAD) * sizeof(float));
        memcpy(Zpad + PAD, Z, d * sizeof(float));

        // Convolution + ReLU
        for (int t = 0; t < d; t++) {
            for (int c = 0; c < C_OUT; c++) {
                float acc = conv_b[c];
                for (int kk = 0; kk < K; kk++) {
                    acc += Zpad[t + kk] * conv_w[c * K + kk];
                }
                conv_out[t * C_OUT + c] = acc > 0 ? acc : 0;
            }
        }

        // Global average pool
        for (int c = 0; c < C_OUT; c++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * C_OUT + c];
            pooled[c] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int u = 0; u < C_OUT; u++) acc += pooled[u] * lin_w[u * C + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```