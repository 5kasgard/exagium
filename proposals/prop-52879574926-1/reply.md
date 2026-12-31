```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel=3, ReLU, global average pooling, linear) with per-position input normalization. Anomalies are local (spike, level shift, frequency change) so a local convolutional filter bank should capture them better than a linear model. The model is very small (~1.5k multiply-adds per window) and deterministic. If dev accuracy does not exceed label-linear (~0.97), the anomalies are not locally separable or the linear model already saturates.
```
```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(1, 8, kernel=3, padding=1) -> ReLU -> GlobalAvgPool -> Linear(8, 2).
Deterministic Adam, fixed seed, single thread."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000
OUT_CHANNELS = 8
KERNEL_SIZE = 3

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    inv_std = 1.0 / std
    Xn = (Xf - mean) * inv_std  # (n, d)

    # weights
    # conv_weight: (out_channels, kernel_size)
    conv_w = (rng.uniform(-1, 1, (OUT_CHANNELS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(OUT_CHANNELS, np.float32)
    # fc_weight: (OUT_CHANNELS, C)
    fc_w = (rng.uniform(-1, 1, (OUT_CHANNELS, C)) * math.sqrt(6.0 / OUT_CHANNELS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    pad = KERNEL_SIZE // 2
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]  # (B, d)
            yy = y[idx]
            B = x.shape[0]

            # forward conv: (B, d, 1) -> pad -> (B, d+2, 1) -> conv -> (B, d, OUT_CHANNELS)
            # we implement as matrix multiply for simplicity and speed in numpy
            # create patches: (B, d, KERNEL_SIZE)
            x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')
            patches = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL_SIZE, axis=1)  # (B, d, K)
            # conv: (B, d, OUT_CHANNELS) = patches @ conv_w.T
            conv_out = np.einsum('bdk,ok->bdo', patches, conv_w) + conv_b  # (B, d, OC)
            h = np.maximum(conv_out, 0)  # ReLU
            # global average pooling over d
            pooled = h.mean(axis=1)  # (B, OC)
            logits = pooled @ fc_w + fc_b  # (B, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # backprop
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w.T  # (B, OC)
            grad_h = grad_pooled[:, None, :] / d  # (B, 1, OC) broadcast to (B, d, OC)
            grad_h *= (conv_out > 0)  # ReLU mask
            grad_conv_w = np.einsum('bdk,bdo->ok', patches, grad_h) + L2 * conv_w
            grad_conv_b = grad_h.sum(axis=(0,1))

            grads = [grad_conv_w.astype(np.float32), grad_conv_b.astype(np.float32),
                     grad_fc_w.astype(np.float32), grad_fc_b.astype(np.float32)]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    # header: magic, version, d, C, OUT_CHANNELS, KERNEL_SIZE
    header = struct.pack("<6i", 0x434F4E56, 1, d, C, OUT_CHANNELS, KERNEL_SIZE)
    # floats: mean[d], inv_std[d], conv_w[OUT_CHANNELS*KERNEL_SIZE], conv_b[OUT_CHANNELS], fc_w[OUT_CHANNELS*C], fc_b[C]
    float_bytes = (mean.astype("<f4").tobytes() +
                   inv_std.astype("<f4").tobytes() +
                   conv_w.astype("<f4").tobytes() +
                   conv_b.astype("<f4").tobytes() +
                   fc_w.astype("<f4").tobytes() +
                   fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + float_bytes)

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
    if (nw < 24) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int version = hd[1];
    int d = hd[2];
    int C = hd[3];
    int OC = hd[4];
    int K = hd[5];
    if (version != 1 || C != 2 || OC != 8 || K != 3 || d != 64) {
        fprintf(stderr, "bad weights: unexpected params\n"); return 3;
    }
    size_t expected_floats = (size_t)d + d + OC*K + OC + OC*C + C;
    if (nw != 24 + (long)expected_floats * 4) {
        fprintf(stderr, "bad weights: size mismatch\n"); return 3;
    }
    const float *fp = (const float *)(wb + 24);
    const float *mean = fp; fp += d;
    const float *inv_std = fp; fp += d;
    const float *conv_w = fp; fp += OC * K;
    const float *conv_b = fp; fp += OC;
    const float *fc_w = fp; fp += OC * C;
    const float *fc_b = fp;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int pad = K / 2;
    float *xn = (float *)malloc(d * sizeof(float));
    float *conv_out = (float *)malloc(d * OC * sizeof(float));
    float *pooled = (float *)malloc(OC * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) * inv_std[j];
        }

        // conv1d with padding=1 (zero pad)
        for (int oc = 0; oc < OC; oc++) {
            for (int j = 0; j < d; j++) {
                float acc = conv_b[oc];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    acc += val * conv_w[oc * K + kk];
                }
                conv_out[j * OC + oc] = acc > 0.0f ? acc : 0.0f; // ReLU
            }
        }

        // global average pooling
        for (int oc = 0; oc < OC; oc++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[j * OC + oc];
            pooled[oc] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int oc = 0; oc < OC; oc++) acc += pooled[oc] * fc_w[oc * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xn); free(conv_out); free(pooled); free(logits);
    free(wb); if (x) free(x);
    return 0;
}
```