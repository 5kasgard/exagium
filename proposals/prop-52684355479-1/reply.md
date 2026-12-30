```hypothesis
Family: label-tcnn (tiny 1D CNN). A 4-filter, kernel-5 convolution with ReLU and global max pooling followed by a linear layer. The anomalies (spike, level shift, frequency change) are local temporal patterns that convolutions can detect with far fewer parameters than a full linear model. Training uses Adam on the 4000 training windows; inference requires only ~1200 multiply-adds per window. If dev accuracy does not exceed label-linear, the anomalies are not better captured by local filters than by global linear features.
```

```python
import json, math, struct, sys

import numpy as np

# Architecture hyperparameters
N_FILTERS = 4
KERNEL_SIZE = 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54434E31  # 'TCN1' little-endian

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

    # Normalize input to [-1, 1] (same as inference)
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # shape (n, 64)

    rng = np.random.default_rng(SEED)
    # Conv weights: (N_FILTERS, KERNEL_SIZE)
    W_conv = (rng.uniform(-1, 1, (N_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    # Linear weights: (N_FILTERS, C)
    W_lin = (rng.uniform(-1, 1, (N_FILTERS, C)) * math.sqrt(6.0 / N_FILTERS)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward_batch(xb):
        # xb: (batch, 64)
        batch = xb.shape[0]
        # Convolution: output length = 64 - 5 + 1 = 60
        conv_out = np.zeros((batch, N_FILTERS, 60), np.float32)
        for f in range(N_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, f, :] += xb[:, k:k+60] * W_conv[f, k]
            conv_out[:, f, :] += b_conv[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pooling over time
        pool_out = conv_out.max(axis=2)  # (batch, N_FILTERS)
        # Linear
        logits = pool_out @ W_lin + b_lin  # (batch, C)
        return logits, conv_out, pool_out

    def backward_batch(xb, yb, logits, conv_out, pool_out):
        batch = xb.shape[0]
        # Softmax gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(batch), yb] -= 1.0
        grad_logits = probs / batch  # (batch, C)

        # Linear gradients
        grad_W_lin = pool_out.T @ grad_logits + L2 * W_lin
        grad_b_lin = grad_logits.sum(axis=0)

        # Pooling gradients (max pooling: gradient flows to max position)
        grad_pool = grad_logits @ W_lin.T  # (batch, N_FILTERS)
        grad_conv = np.zeros_like(conv_out)
        for f in range(N_FILTERS):
            max_idx = conv_out[:, f, :].argmax(axis=1)
            for b in range(batch):
                grad_conv[b, f, max_idx[b]] = grad_pool[b, f]

        # ReLU gradient
        grad_conv[conv_out <= 0] = 0

        # Convolution gradients
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        for f in range(N_FILTERS):
            for k in range(KERNEL_SIZE):
                grad_W_conv[f, k] = (xb[:, k:k+60] * grad_conv[:, f, :]).sum(axis=0).sum() + L2 * W_conv[f, k]
            grad_b_conv[f] = grad_conv[:, f, :].sum()

        return [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xf[idx], y[idx]
            logits, conv_out, pool_out = forward_batch(xb)
            grads = backward_batch(xb, yb, logits, conv_out, pool_out)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, n_filters, kernel_size, d, C; then conv weights, conv bias, linear weights, linear bias
    out = struct.pack("<5i", MAGIC, N_FILTERS, KERNEL_SIZE, d, C)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_filters = hd[1], kernel_size = hd[2], d = hd[3], C = hd[4];
    if (d != 64 || n_filters != 4 || kernel_size != 5 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    const int conv_out_len = d - kernel_size + 1; // 60
    long expected = 20L + 4L * ((long)n_filters * kernel_size + n_filters + (long)n_filters * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)n_filters * kernel_size;
    const float *W_lin = b_conv + n_filters;
    const float *b_lin = W_lin + (long)n_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64];
    float conv_out[4][60];
    float pool_out[4];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize to [-1, 1]
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution + bias
        for (int f = 0; f < n_filters; f++) {
            for (int t = 0; t < conv_out_len; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += xf[t + kk] * W_conv[f * kernel_size + kk];
                }
                conv_out[f][t] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global max pooling
        for (int f = 0; f < n_filters; f++) {
            float m = conv_out[f][0];
            for (int t = 1; t < conv_out_len; t++) if (conv_out[f][t] > m) m = conv_out[f][t];
            pool_out[f] = m;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < n_filters; f++) sum += pool_out[f] * W_lin[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```