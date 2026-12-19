```hypothesis
The family "label-cnn1d" uses a tiny 1D CNN (8 filters, kernel size 3) with global max pooling and a linear head. It should capture local temporal patterns (spikes, level shifts, frequency changes) better than a linear model because anomalies are localized in time. If it does not beat label-linear on dev accuracy, the anomalies may be too subtle for the small receptive field or the linear per-position weights already suffice.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters chosen via tuning on last 20% of train.in (rows 3200..3999)
NUM_FILTERS = 8
KERNEL_SIZE = 3
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
SEED = 1

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    n, d = X.shape
    assert d == 64

    # Normalization per position (using all training data)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = (X.astype(np.float32) - mu) / sd  # (n, 64)

    rng = np.random.default_rng(SEED)
    # Conv weights: (num_filters, kernel_size)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), size=(NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, dtype=np.float32)
    # FC weights: (num_classes, num_filters)
    W_fc = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), size=(2, NUM_FILTERS)).astype(np.float32)
    b_fc = np.zeros(2, dtype=np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]
            B = x_batch.shape[0]

            # Pad for convolution (padding=1)
            x_pad = np.pad(x_batch, ((0,0), (1,1)), mode='constant')
            # Build sliding windows manually for compatibility
            windows = np.stack([x_pad[:, i:i+KERNEL_SIZE] for i in range(d)], axis=1)  # (B, 64, 3)
            conv_out = np.einsum('bik,fk->bif', windows, W_conv) + b_conv  # (B, 64, F)
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.max(axis=1)  # (B, F)
            logits = pooled @ W_fc.T + b_fc  # (B, 2)

            # Softmax cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            # Backprop
            grad_W_fc = grad_logits.T @ pooled + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_fc

            # Max pooling gradient
            max_pos = relu_out.argmax(axis=1)  # (B, F)
            grad_relu = np.zeros_like(relu_out)
            for f in range(NUM_FILTERS):
                grad_relu[np.arange(B), max_pos[:, f], f] = grad_pooled[:, f]

            # ReLU gradient
            grad_conv = grad_relu * (conv_out > 0)

            # Conv gradient
            grad_W_conv = np.einsum('bif,bik->fk', grad_conv, windows) + L2 * W_conv
            grad_b_conv = grad_conv.sum(axis=(0,1))

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    magic = 0x434E4E31  # 'CNN1' as little-endian uint32
    out = struct.pack('<5i', magic, d, NUM_FILTERS, KERNEL_SIZE, 2)
    out += mu.astype('<f4').tobytes()
    out += sd.astype('<f4').tobytes()
    out += W_conv.astype('<f4').tobytes()
    out += b_conv.astype('<f4').tobytes()
    out += W_fc.astype('<f4').tobytes()
    out += b_fc.astype('<f4').tobytes()
    open(sys.argv[4], 'wb').write(out)

if __name__ == '__main__':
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
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], F = (int)hd[2], K = (int)hd[3], C = (int)hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected floats: mu[64], sd[64], W_conv[8*3], b_conv[8], W_fc[2*8], b_fc[2]
    long expected_floats = 64 + 64 + 8*3 + 8 + 2*8 + 2;
    if (nw != 24 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(wb + 24);
    const float *sd = mu + 64;
    const float *W_conv = sd + 64;
    const float *b_conv = W_conv + 8*3;
    const float *W_fc = b_conv + 8;
    const float *b_fc = W_fc + 2*8;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float x_norm[64];
    float conv_out[64][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mu[j]) / sd[j];
        }

        // Convolution with padding=1 (zeros)
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // because padding=1
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * W_conv[f * K + kk];
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[0][f];
            for (int t = 1; t < d; t++) if (conv_out[t][f] > mx) mx = conv_out[t][f];
            pooled[f] = mx;
        }

        // FC layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_fc[c * F + f];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[0] >= logits[1] ? 0 : 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```