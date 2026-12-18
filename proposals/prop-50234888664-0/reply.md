```hypothesis
Family: label-conv1d (1D convolution + global pooling + linear). 
Why: Anomalies are local temporal patterns (spikes, frequency shifts) that convolutions detect with translation invariance; global pooling summarizes presence. 
Failure: If dev accuracy <= label-linear, the patterns are not local or the model capacity is insufficient.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
NUM_FILTERS = 8
KERNEL_SIZE = 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel_size):
    # x: (n, d, 1) -> (n, d, kernel_size)
    n, d, _ = x.shape
    pad = kernel_size // 2
    xp = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, (kernel_size,1), axis=(1,2)).squeeze(-1)
    return cols  # (n, d, kernel_size)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Per-byte normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, d)
    Xn = Xn[:, :, None]  # (n, d, 1)

    # Parameters
    conv_W = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    linear_W = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, linear_W, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx]          # (b, d, 1)
            yb = y[idx]           # (b,)

            # Forward
            cols = im2col(xb, KERNEL_SIZE)          # (b, d, K)
            conv_out = np.einsum('bdk,fk->bfd', cols, conv_W) + conv_b  # (b, d, F)
            relu_out = np.maximum(conv_out, 0)      # (b, d, F)
            pool_out = relu_out.mean(axis=1)        # (b, F)
            logits = pool_out @ linear_W + linear_b # (b, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)           # (b, C)

            # Backward linear
            grad_linear_W = pool_out.T @ grad_logits + L2 * linear_W
            grad_linear_b = grad_logits.sum(axis=0)

            # Backward pool
            grad_pool = grad_logits @ linear_W.T    # (b, F)

            # Backward ReLU
            grad_relu = grad_pool[:, None, :] * (conv_out > 0)  # (b, d, F)

            # Backward conv
            grad_conv_b = grad_relu.sum(axis=(0,1))
            grad_conv_W = np.einsum('bdk,bfd->fk', cols, grad_relu) + L2 * conv_W

            grads = [grad_conv_W, grad_conv_b, grad_linear_W, grad_linear_b]

            # Adam update
            t = 0
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                t += 1
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x434E4E31  # 'CNN1' little-endian
    header = struct.pack("<5i", magic, d, C, NUM_FILTERS, KERNEL_SIZE)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        conv_W.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        linear_W.astype("<f4").tobytes() +
        linear_b.astype("<f4").tobytes()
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
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || d != 64 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected weight size: header(20) + mean(d) + sd(d) + conv_W(F*K) + conv_b(F) + linear_W(F*C) + linear_b(C)
    long expected = 20 + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(wb + 20);
    const float *mean = ptr; ptr += d;
    const float *sd   = ptr; ptr += d;
    const float *conv_W = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *linear_W = ptr; ptr += F * C;
    const float *linear_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / sd[j];
        }

        // Convolution with padding='same', stride=1
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - pad + kk;
                    if (idx >= 0 && idx < d) sum += norm[idx] * w[kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pool_out[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * linear_W[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```