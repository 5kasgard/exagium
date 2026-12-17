```hypothesis
Family: label-conv1d — a 1D CNN (kernel=3, 16 channels, ReLU, global max-pool, linear) with per-position input normalization. The quantized sinusoids have smooth local structure; anomalies (spikes, level shifts, frequency changes) manifest as local discontinuities that a width-3 kernel can detect (high derivatives, pattern breaks). Weight sharing across time gives strong inductive bias for shift-invariant anomaly detection with only ~200 params. If dev accuracy doesn't beat label-linear by ≥1%, the anomalies aren't locally detectable or the model is underfit.
```
```python
"""label-conv1d: 1D CNN for anomaly detection on 64-byte quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(1->16, k=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(16->2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(200, ceil(600000/n)). Deterministic seed=1."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 200
C_OUT, KERNEL = 16, 3
PAD = KERNEL // 2  # 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    b = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(b), y] -= 1.0
    return probs / b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 64
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, 64)

    # Pad for convolution (edge padding)
    Xp = np.pad(Xn, ((0, 0), (PAD, PAD)), mode='edge')  # (n, 66)

    # im2col matrix: (n, 64, 3)
    Xcol = np.empty((n, d, KERNEL), np.float32)
    for k in range(KERNEL):
        Xcol[:, :, k] = Xp[:, k:k+d]

    # Initialize parameters (He init for ReLU)
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL), (C_OUT, KERNEL)).astype(np.float32)
    conv_b = np.zeros(C_OUT, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / C_OUT), (C_OUT, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_col = Xcol[idx]  # (b, 64, 3)
            yy = y[idx]  # (b,)
            b = x_col.shape[0]

            # Forward
            conv_out = x_col @ conv_w.T + conv_b  # (b, 64, C_OUT)
            h = np.maximum(conv_out, 0)
            h_max = h.max(axis=1)  # (b, C_OUT)
            h_argmax = h.argmax(axis=1)  # (b, C_OUT)
            logits = h_max @ fc_w + fc_b  # (b, C)

            # Loss gradient
            d_logits = softmax_cross_entropy_grad(logits, yy)  # (b, C)

            # Backward FC
            d_fc_w = h_max.T @ d_logits + L2 * fc_w
            d_fc_b = d_logits.sum(axis=0)
            d_h_max = d_logits @ fc_w.T  # (b, C_OUT)

            # Backward max pool
            d_h = np.zeros_like(h)
            for c in range(C_OUT):
                d_h[np.arange(b), h_argmax[:, c], c] = d_h_max[:, c]

            # Backward ReLU
            d_conv_out = d_h * (conv_out > 0)

            # Backward Conv
            d_conv_w = np.sum(x_col.transpose(0, 2, 1) @ d_conv_out, axis=0).T + L2 * conv_w
            d_conv_b = d_conv_out.sum(axis=(0, 1))

            # Adam update
            grads = [d_conv_w, d_conv_b, d_fc_w, d_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights: magic, d, C_OUT, KERNEL, C; mean[d], std[d], conv_w, conv_b, fc_w, fc_b (all float32)
    magic = 0x434E5631  # 'CNV1'
    out = struct.pack("<5i", magic, d, C_OUT, KERNEL, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D CNN: per-position z-score -> Conv1d(1->16, k=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(16->2).
 * Weights format: magic(0x434E5631), d, C_OUT, KERNEL, C; mean[d], std[d], conv_w[C_OUT][KERNEL], conv_b[C_OUT], fc_w[C_OUT][C], fc_b[C]. All float32. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C_OUT = hd[2], KERNEL = hd[3], C = hd[4];
    if (d != 64 || KERNEL != 3 || C_OUT != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + (long)d * 8 + (long)C_OUT * KERNEL * 4 + (long)C_OUT * 4 + (long)C_OUT * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *ptr = wb + 20;
    float *mean = (float *)ptr; ptr += d * 4;
    float *std = (float *)ptr; ptr += d * 4;
    float *conv_w = (float *)ptr; ptr += C_OUT * KERNEL * 4;
    float *conv_b = (float *)ptr; ptr += C_OUT * 4;
    float *fc_w = (float *)ptr; ptr += C_OUT * C * 4;
    float *fc_b = (float *)ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * C_OUT * sizeof(float));
    float *h_max = malloc(C_OUT * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1d with edge padding
        for (int c = 0; c < C_OUT; c++) {
            float bias = conv_b[c];
            const float *w = conv_w + c * KERNEL;
            for (int j = 0; j < d; j++) {
                float acc = bias;
                int idx0 = j - 1; if (idx0 < 0) idx0 = 0;
                acc += x_norm[idx0] * w[0];
                acc += x_norm[j] * w[1];
                int idx2 = j + 1; if (idx2 >= d) idx2 = d - 1;
                acc += x_norm[idx2] * w[2];
                conv_out[j * C_OUT + c] = acc;
            }
        }

        // ReLU + Global Max Pool
        for (int c = 0; c < C_OUT; c++) {
            float maxv = conv_out[c];
            for (int j = 1; j < d; j++) {
                float v = conv_out[j * C_OUT + c];
                if (v > maxv) maxv = v;
            }
            h_max[c] = maxv > 0 ? maxv : 0.0f;
        }

        // FC layer
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int u = 0; u < C_OUT; u++) {
                acc += h_max[u] * fc_w[u * C + c];
            }
            logits[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```