```hypothesis
Family: label-tconv (tiny 1D CNN). Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small convolutional kernel can detect better than per-position linear weights. The model uses per-position z-scoring, a 3-tap 8-channel conv+ReLU, global average pooling, and a linear head. It should beat label-linear on dev accuracy; if dev accuracy <= label-linear, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

KERNEL = 3
CHANNELS = 8
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 50
L2 = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mean) / std

    fan_in = KERNEL
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in), (CHANNELS, KERNEL))).astype(np.float32)
    conv_b = np.zeros(CHANNELS, np.float32)
    fan_in_fc = CHANNELS
    fc_w = (rng.normal(0, math.sqrt(2.0 / fan_in_fc), (C, CHANNELS))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    out_len = d - KERNEL + 1
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]
            B = x.shape[0]

            conv_out = np.zeros((B, CHANNELS, out_len), np.float32)
            for c in range(CHANNELS):
                for k in range(KERNEL):
                    conv_out[:, c, :] += x[:, k:k + out_len] * conv_w[c, k]
                conv_out[:, c, :] += conv_b[c]
            relu_out = np.maximum(conv_out, 0)
            feat = relu_out.mean(axis=2)
            logits = feat @ fc_w.T + fc_b

            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B

            grad_fc_w = grad_logits.T @ feat + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_feat = grad_logits @ fc_w
            grad_relu = grad_feat[:, :, None] / out_len * (conv_out > 0)
            grad_conv_b = grad_relu.sum(axis=(0, 2))
            grad_conv_w = np.zeros_like(conv_w)
            for c in range(CHANNELS):
                for k in range(KERNEL):
                    grad_conv_w[c, k] = (grad_relu[:, c, :] * x[:, k:k + out_len]).sum() + L2 * conv_w[c, k]

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    header = struct.pack("<5i", 0x54434E31, d, KERNEL, CHANNELS, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], KERNEL = hd[2], CHANNELS = hd[3], C = hd[4];
    if (d != 64 || KERNEL != 3 || CHANNELS != 8 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int out_len = d - KERNEL + 1;

    long expected = 20 + (long)d * 8 + (long)CHANNELS * KERNEL * 4 + (long)CHANNELS * 4 + (long)C * CHANNELS * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *conv_w = ptr; ptr += (long)CHANNELS * KERNEL;
    const float *conv_b = ptr; ptr += CHANNELS;
    const float *fc_w = ptr; ptr += (long)C * CHANNELS;
    const float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *x_norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * CHANNELS * out_len);
    float *feat = malloc(sizeof(float) * CHANNELS);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int c = 0; c < CHANNELS; c++) {
            for (int p = 0; p < out_len; p++) {
                float acc = conv_b[c];
                for (int kk = 0; kk < KERNEL; kk++) {
                    acc += x_norm[p + kk] * conv_w[c * KERNEL + kk];
                }
                conv_out[c * out_len + p] = acc > 0 ? acc : 0;
            }
        }

        for (int c = 0; c < CHANNELS; c++) {
            float sum = 0;
            for (int p = 0; p < out_len; p++) sum += conv_out[c * out_len + p];
            feat[c] = sum / out_len;
        }

        for (int cls = 0; cls < C; cls++) {
            float acc = fc_b[cls];
            for (int c = 0; c < CHANNELS; c++) {
                acc += feat[c] * fc_w[cls * CHANNELS + c];
            }
            logits[cls] = acc;
        }

        unsigned char best = 0;
        for (int cls = 1; cls < C; cls++) if (logits[cls] > logits[best]) best = (unsigned char)cls;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```