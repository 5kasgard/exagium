```hypothesis
Family: label-tinycnn. A 1D CNN (16 filters, kernel 3, ReLU, global average pooling, linear) on per-position z-scored bytes.
Why: Anomalies are local (spike, level shift, frequency change) so a small convolutional layer can detect them better than a linear per-byte model.
Failure: If dev accuracy does not exceed label-linear, the anomalies are linearly separable in the normalized space.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
F = 16          # conv filters
K = 3           # kernel size
C = 2           # classes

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
    assert d == 64, "expected 64-byte windows"

    # Per-position z-score
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std               # (n, d)
    X = X[:, None, :]                  # (n, 1, d)

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    conv_w = rng.normal(0, math.sqrt(2.0 / (1 * K)), (F, 1, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w  = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    lin_b  = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]                 # (b, 1, d)
            yy = y[idx]
            b = x.shape[0]

            # Forward
            # Conv with padding=1
            x_pad = np.pad(x[:, 0, :], ((0,0),(1,1)), mode='constant')  # (b, d+2)
            conv_out = np.zeros((b, F, d), np.float32)
            for f in range(F):
                for kk in range(K):
                    conv_out[:, f, :] += x_pad[:, kk:kk+d] * conv_w[f, 0, kk]
            conv_out += conv_b[None, :, None]
            relu_out = np.maximum(conv_out, 0)
            gap = relu_out.mean(axis=2)                     # (b, F)
            logits = gap @ lin_w + lin_b                    # (b, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(b), yy] -= 1.0
            grad_logits /= b

            # Backprop linear
            grad_lin_w = gap.T @ grad_logits                # (F, C)
            grad_lin_b = grad_logits.sum(axis=0)
            # Backprop GAP
            grad_gap = grad_logits @ lin_w.T                # (b, F)
            # Backprop ReLU
            grad_relu = grad_gap[:, :, None] * (conv_out > 0)  # (b, F, d)
            # Backprop conv
            grad_conv_b = grad_relu.sum(axis=(0,2))         # (F,)
            grad_conv_w = np.zeros_like(conv_w)
            for f in range(F):
                for kk in range(K):
                    grad_conv_w[f, 0, kk] = np.sum(grad_relu[:, f, :] * x_pad[:, kk:kk+d])
            # L2 regularization
            grad_conv_w += L2 * conv_w
            grad_lin_w  += L2 * lin_w

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights: magic, d, F, K, C, mean[d], std[d], conv_w[F*1*K], conv_b[F], lin_w[F*C], lin_b[C]
    magic = 0x434E4E31  # "CNN1"
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)F * 1 * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * 1 * K;
    const float *lin_w  = conv_b + F;
    const float *lin_b  = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *in       = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * d);
    float *gap      = malloc(sizeof(float) * F);
    float *logits   = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) in[j] = (xi[j] - mean[j]) / std[j];

        // Conv1D with padding=1, ReLU fused
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;
                    float val = (idx >= 0 && idx < d) ? in[idx] : 0.0f;
                    sum += val * conv_w[(f * 1 + 0) * K + kk];
                }
                conv_out[f * d + j] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[f * d + j];
            gap[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += gap[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```