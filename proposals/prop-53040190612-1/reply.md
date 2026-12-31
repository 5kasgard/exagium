```hypothesis
Family: label-conv1d. A 1D convolutional network with weight sharing across the 64 time steps detects local anomalies (spikes, level shifts, frequency changes) more efficiently than a fully connected linear model. The model uses per-position normalization, a small convolutional layer (16 filters, kernel 3), ReLU, global max pooling, and a linear classifier. Expected to beat label-linear on dev accuracy because anomalies are translation-invariant local patterns; if dev accuracy does not improve or inference cost per item exceeds label-linear, the hypothesis fails.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
F = 16          # number of filters
K = 3           # kernel size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    C = card["classes"]
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-position normalization (fixed, not learned)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X.astype(np.float32) - mu) / sd)  # (n, 64)

    # Initialize parameters
    # conv weights: (F, K)
    W_conv = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    # linear weights: (F, C)
    W_lin = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(x):
        # x: (batch, 64)
        # conv with padding same, stride 1, zero padding
        batch = x.shape[0]
        # pad
        pad = K // 2
        x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')
        # output (batch, 64, F)
        out = np.zeros((batch, d, F), dtype=np.float32)
        for f in range(F):
            for i in range(d):
                out[:, i, f] = np.dot(x_pad[:, i:i+K], W_conv[f]) + b_conv[f]
        out = np.maximum(out, 0)  # ReLU
        # global max pooling
        pooled = out.max(axis=1)  # (batch, F)
        # linear
        logits = pooled @ W_lin + b_lin  # (batch, C)
        return logits, pooled, out

    def softmax_grad(logits, y_idx):
        # logits: (batch, C)
        max_logits = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - max_logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)  # (batch, C)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_norm[idx]
            yb = y[idx]
            logits, pooled, conv_out = forward(xb)
            grad_logits = softmax_grad(logits, yb)  # (batch, C)

            # Linear gradients
            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)

            # Backprop through pooling: grad_pooled = grad_logits @ W_lin.T
            grad_pooled = grad_logits @ W_lin.T  # (batch, F)

            # Backprop through max pooling: route gradient to max positions
            grad_conv = np.zeros_like(conv_out)  # (batch, 64, F)
            for f in range(F):
                max_pos = conv_out[:, :, f].argmax(axis=1)
                for b_idx, pos in enumerate(max_pos):
                    grad_conv[b_idx, pos, f] = grad_pooled[b_idx, f]

            # Backprop through ReLU
            grad_conv[conv_out <= 0] = 0

            # Conv gradients
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            x_pad = np.pad(xb, ((0,0), (pad, pad)), mode='constant')
            for f in range(F):
                for i in range(d):
                    grad_b_conv[f] += grad_conv[:, i, f].sum()
                    for k in range(K):
                        grad_W_conv[f, k] += np.dot(x_pad[:, i+k], grad_conv[:, i, f])
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x434E5631 ("CNV1")
    # Format: int32 magic, d, F, K, C; float32 mu[64], sd[64], W_conv[F*K], b_conv[F], W_lin[F*C], b_lin[C]
    magic = 0x434E5631
    header = struct.pack("<5i", magic, d, F, K, C)
    body = mu.tobytes() + sd.tobytes() + W_conv.tobytes() + b_conv.tobytes() + W_lin.tobytes() + b_lin.tobytes()
    open(sys.argv[4], "wb").write(header + body)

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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434E5631) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)d * 4 * 2 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int pad = K / 2;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            float s = sd[j];
            x_norm[j] = (xi[j] - mu[j]) / (s != 0.0f ? s : 1.0f);
        }

        // convolution with padding same, zero padding
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * W_conv[f * K + kk];
                }
                conv_out[j * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_lin[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    free(wbuf);
    return 0;
}
```