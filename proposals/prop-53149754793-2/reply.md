```hypothesis
Family: tinycnn_maxpool. A 1D CNN with 8 filters (kernel 5, padding 2), ReLU, global max-pooling, and a 2-class linear head. The 64-sample windows are quantized sinusoids; anomalies are local (spikes) or global (level/frequency shifts). Convolutional filters learn frequency/discontinuity detectors; max-pooling aggregates the strongest response across time, making it sensitive to brief spikes and persistent shifts. The model is tiny (~66 params) so inference is fast (≈3k instructions). If dev accuracy is below 0.975 or instructions exceed 5000, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

# Architecture hyperparameters
N_FILTERS = 8
KERNEL_SIZE = 5
PADDING = 2          # (KERNEL_SIZE - 1) // 2  -> output length = input length = 64
HIDDEN = N_FILTERS   # after global max-pool
CLASSES = 2
SEED = 1
LR = 3e-3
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
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64

    # Normalize input to [-1, 1] (quantization: (x+4)/8*255 -> x in [-4,4] approx)
    # We'll use fixed scaling: (byte - 127.5) / 127.5
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5  # shape (n, 64)

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # conv_weight: (N_FILTERS, 1, KERNEL_SIZE)
    conv_w = (rng.uniform(-1, 1, (N_FILTERS, 1, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, dtype=np.float32)
    # linear: (CLASSES, HIDDEN)
    lin_w = (rng.uniform(-1, 1, (CLASSES, HIDDEN)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    lin_b = np.zeros(CLASSES, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, 64)
            yy = y[idx]         # (B,)

            # Forward
            B = x.shape[0]
            # Add channel dim: (B, 1, 64)
            x_in = x[:, None, :]
            # Convolution with padding
            # We'll implement as im2col for simplicity (small sizes)
            # Output length = 64
            out_len = 64
            # im2col: (B, 1, 64) -> (B, KERNEL_SIZE, 64) patches
            # Actually we need patches for each filter position: (B, KERNEL_SIZE, out_len)
            # We'll do a simple loop for clarity (B*64*5*8 = 1.6M ops per batch, fine)
            conv_out = np.zeros((B, N_FILTERS, out_len), dtype=np.float32)
            for f in range(N_FILTERS):
                w = conv_w[f, 0]  # (5,)
                b = conv_b[f]
                for p in range(out_len):
                    start = p - PADDING
                    # valid indices
                    val = b
                    for k in range(KERNEL_SIZE):
                        idx_in = start + k
                        if 0 <= idx_in < 64:
                            val += x_in[:, 0, idx_in] * w[k]
                    conv_out[:, f, p] = val

            # ReLU
            relu_out = np.maximum(conv_out, 0.0)
            # Global max pooling over time (axis=2)
            pooled = relu_out.max(axis=2)  # (B, N_FILTERS)

            # Linear
            logits = pooled @ lin_w.T + lin_b  # (B, 2)

            # Softmax cross-entropy gradient
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, 2)

            # Backprop linear
            grad_lin_w = grad_logits.T @ pooled + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)

            # Backprop through pooling: gradient flows only to max positions
            grad_pooled = grad_logits @ lin_w  # (B, N_FILTERS)
            # Create mask of max positions
            max_mask = (relu_out == pooled[:, :, None])  # (B, N_FILTERS, 64)
            # For ties, we can distribute gradient equally? Use first max only (like argmax).
            # We'll use the mask as is; if multiple max, gradient splits (but ReLU gradient is 1 for >0).
            # Actually we need gradient w.r.t relu_out: only max positions get gradient.
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(N_FILTERS):
                    max_pos = np.where(max_mask[b, f])[0]
                    if len(max_pos) > 0:
                        grad_relu[b, f, max_pos] = grad_pooled[b, f] / len(max_pos)

            # Backprop through ReLU: gradient only where conv_out > 0
            grad_conv = grad_relu * (conv_out > 0)

            # Backprop convolution
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(N_FILTERS):
                grad_conv_b[f] = grad_conv[:, f, :].sum()
                for k in range(KERNEL_SIZE):
                    # For each kernel position, we need to match input indices
                    # grad_conv_w[f, 0, k] = sum_{b,p} grad_conv[b,f,p] * x_in[b,0,p - PADDING + k] (if valid)
                    total = 0.0
                    for p in range(out_len):
                        idx_in = p - PADDING + k
                        if 0 <= idx_in < 64:
                            total += np.dot(grad_conv[:, f, p], x_in[:, 0, idx_in])
                    grad_conv_w[f, 0, k] = total
                grad_conv_w[f] += L2 * conv_w[f]

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Format: magic, d, N_FILTERS, KERNEL_SIZE, PADDING, CLASSES
    # then conv_w (N_FILTERS * KERNEL_SIZE), conv_b (N_FILTERS), lin_w (CLASSES * N_FILTERS), lin_b (CLASSES)
    magic = 0x54434E31  # "TCN1"
    header = struct.pack("<6i", magic, d, N_FILTERS, KERNEL_SIZE, PADDING, CLASSES)
    # Flatten in C-order (row-major)
    conv_w_flat = conv_w.reshape(-1).astype("<f4")
    conv_b_flat = conv_b.astype("<f4")
    lin_w_flat = lin_w.reshape(-1).astype("<f4")
    lin_b_flat = lin_b.astype("<f4")
    out = header + conv_w_flat.tobytes() + conv_b_flat.tobytes() + lin_w_flat.tobytes() + lin_b_flat.tobytes()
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
    if (nw < 24 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_filters = hd[2], kernel_size = hd[3], padding = hd[4], classes = hd[5];
    if (d != 64 || classes != 2 || n_filters <= 0 || kernel_size != 5 || padding != 2) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 24 + 4L * ((long)n_filters * kernel_size + n_filters + (long)classes * n_filters + classes);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 6);
    const float *conv_b = conv_w + (long)n_filters * kernel_size;
    const float *lin_w = conv_b + n_filters;
    const float *lin_b = lin_w + (long)classes * n_filters;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * n_filters * 64);
    float *pooled = malloc(sizeof(float) * n_filters);
    float *logits = malloc(sizeof(float) * classes);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1, 1] as in training
        float in[64];
        for (int j = 0; j < 64; j++) {
            in[j] = (xi[j] - 127.5f) / 127.5f;
        }

        // Convolution + ReLU
        for (int f = 0; f < n_filters; f++) {
            const float *w = conv_w + f * kernel_size;
            float b = conv_b[f];
            float max_val = -1e30f;
            for (int p = 0; p < 64; p++) {
                float val = b;
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = p - padding + kk;
                    if (idx >= 0 && idx < 64) val += in[idx] * w[kk];
                }
                // ReLU
                if (val < 0) val = 0.0f;
                conv_out[f * 64 + p] = val;
                if (val > max_val) max_val = val;
            }
            pooled[f] = max_val;
        }

        // Linear layer
        for (int c = 0; c < classes; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < n_filters; f++) {
                sum += pooled[f] * lin_w[c * n_filters + f];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pooled); free(logits);
    return 0;
}
```