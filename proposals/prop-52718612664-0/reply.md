```hypothesis
A tiny 1D CNN (16 filters, kernel 3, ReLU, global average pooling, linear head) captures local temporal patterns (spikes, level shifts, frequency changes) better than a linear model on raw bytes, while staying extremely cheap (~3k FLOPs/item). If dev accuracy ≤ 0.97, the family does not justify its complexity.
```

```python
"""anomaly-cnn1d: 1D CNN for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  uint32 magic=0x414E4F4D, input_len=64, conv_filters=16, kernel_size=3, num_classes=2
  float32 mean[64], std[64]
  float32 conv_w[16*3], conv_b[16]
  float32 fc_w[2*16], fc_b[2]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
EPOCHS = 50
BATCH = 64
L2 = 1e-5
FILTERS = 16
KERNEL = 3
PADDING = 1  # same length

rng = np.random.default_rng(SEED)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def he_init(fan_in, fan_out):
    return (rng.uniform(-1, 1, (fan_out, fan_in)) * math.sqrt(6.0 / fan_in)).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 64

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, 64)

    # model parameters
    conv_w = he_init(KERNEL, FILTERS)          # (16, 3)
    conv_b = np.zeros(FILTERS, np.float32)
    fc_w = he_init(FILTERS, 2)                 # (2, 16)
    fc_b = np.zeros(2, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    adam_m = [np.zeros_like(p) for p in params]
    adam_v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(x):  # x: (B, 64)
        # conv1d with padding=1
        B = x.shape[0]
        x_pad = np.pad(x, ((0, 0), (PADDING, PADDING)), mode='constant')  # (B, 66)
        # manual convolution: 16 filters, kernel 3
        h = np.zeros((B, 64, FILTERS), np.float32)
        for f in range(FILTERS):
            w = conv_w[f]  # (3,)
            for k in range(3):
                h[:, :, f] += x_pad[:, k:k+64] * w[k]
            h[:, :, f] += conv_b[f]
        h = np.maximum(h, 0)  # ReLU
        # global average pooling
        pooled = h.mean(axis=1)  # (B, 16)
        # linear
        logits = pooled @ fc_w.T + fc_b  # (B, 2)
        return logits, h, pooled

    def softmax_cross_entropy_grad(logits, labels):
        # logits (B,2), labels (B,)
        max_log = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - max_log)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return probs / len(labels)  # (B,2)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xn[idx]
            yb = y[idx]
            logits, h, pooled = forward(xb)
            grad_logits = softmax_cross_entropy_grad(logits, yb)  # (B,2)

            # gradients
            grad_fc_w = grad_logits.T @ pooled + L2 * fc_w  # (2,16)
            grad_fc_b = grad_logits.sum(axis=0)             # (2,)

            grad_pooled = grad_logits @ fc_w                # (B,16)
            grad_h = grad_pooled[:, None, :] / 64.0         # (B,1,16) broadcast to (B,64,16)
            grad_h *= (h > 0)                               # ReLU mask

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            x_pad = np.pad(xb, ((0, 0), (PADDING, PADDING)), mode='constant')  # (B,66)
            for f in range(FILTERS):
                for k in range(3):
                    grad_conv_w[f, k] = (x_pad[:, k:k+64] * grad_h[:, :, f]).sum() + L2 * conv_w[f, k]
                grad_conv_b[f] = grad_h[:, :, f].sum()

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                adam_m[i] = beta1 * adam_m[i] + (1 - beta1) * g
                adam_v[i] = beta2 * adam_v[i] + (1 - beta2) * g * g
                m_hat = adam_m[i] / (1 - beta1 ** t)
                v_hat = adam_v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # export
    magic = 0x414E4F4D
    hdr = struct.pack("<5I", magic, d, FILTERS, KERNEL, 2)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```

```c
/* anomaly-cnn1d infer.c */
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
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], F = hdr[2], K = hdr[3], C = hdr[4];
    if (d != 64 || F != 16 || K != 3 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20 + (size_t)d * 4 * 2 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)C * F * 4 + (size_t)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *xn = malloc(d * sizeof(float));
    float *pad = malloc((d + 2) * sizeof(float));
    float *h = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];
        // pad
        pad[0] = 0; pad[1] = 0;
        memcpy(pad + 2, xn, d * sizeof(float));
        pad[d + 2] = 0; pad[d + 3] = 0;
        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) acc += pad[t + kk] * w[kk];
                h[t * F + f] = acc > 0 ? acc : 0;
            }
        }
        // global average pooling
        for (int f = 0; f < F; f++) {
            float s = 0;
            for (int t = 0; t < d; t++) s += h[t * F + f];
            pooled[f] = s / d;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * fc_w[c * F + f];
            logits[c] = acc;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```