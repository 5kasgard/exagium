```hypothesis
Family: anocnn (1D CNN with global average pooling). The task involves detecting anomalies in 64-sample sinusoidal signals; a small shift-invariant convolutional layer can capture local waveform distortions (spikes, level shifts, frequency changes) better than a fully linear model. Global pooling reduces temporal resolution to a fixed-size representation, followed by a linear classifier. This should exceed label-linear's 0.9695 accuracy while keeping inference cost low (≈2k multiply-adds per item). Failure would be dev accuracy ≤0.97 or instruction count >10k/item.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
NUM_FILTERS = 8
KERNEL_SIZE = 5  # odd, padding = KERNEL_SIZE//2
PADDING = KERNEL_SIZE // 2
NUM_CLASSES = 2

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
    d = X.shape[1]
    assert d == 64
    rng = np.random.default_rng(SEED)

    # Per-position z-scoring
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (N, d)

    # Model parameters
    # Conv: (num_filters, kernel_size)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # FC: (num_filters, num_classes)
    W_fc = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, NUM_CLASSES)).astype(np.float32)
    b_fc = np.zeros(NUM_CLASSES, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    N = Xn.shape[0]
    steps_per_epoch = math.ceil(N / BATCH)
    total_steps = EPOCHS * steps_per_epoch

    # Pre-padded input for convolution (will be updated each batch)
    # We'll implement convolution via im2col for speed
    def im2col(x_pad):  # x_pad: (B, d + 2*pad)
        B = x_pad.shape[0]
        cols = np.zeros((B, d, KERNEL_SIZE), np.float32)
        for k in range(KERNEL_SIZE):
            cols[:, :, k] = x_pad[:, k:k+d]
        return cols  # (B, d, KERNEL_SIZE)

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Pad
            x_pad = np.pad(x, ((0,0), (PADDING, PADDING)), mode='constant')  # (B, d+2*pad)
            cols = im2col(x_pad)  # (B, d, KERNEL_SIZE)

            # Conv forward: (B, d, num_filters)
            conv_out = np.einsum('bdk,fk->bdf', cols, W_conv) + b_conv  # (B, d, F)
            relu_out = np.maximum(conv_out, 0)

            # Global average pool: (B, num_filters)
            pool = relu_out.mean(axis=1)

            # FC forward: (B, num_classes)
            logits = pool @ W_fc + b_fc

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            grad_logits = probs.copy()
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B

            # FC backward
            grad_W_fc = pool.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_fc.T  # (B, F)

            # Pool backward (average pool)
            grad_relu = grad_pool[:, None, :] / d  # (B, 1, F) -> broadcast to (B, d, F)

            # ReLU backward
            grad_conv = grad_relu * (conv_out > 0)

            # Conv backward
            # grad_W_conv: (F, K) = sum_b sum_t grad_conv[b,t,f] * cols[b,t,k]
            grad_W_conv = np.einsum('bdf,bdk->fk', grad_conv, cols) + L2 * W_conv
            grad_b_conv = grad_conv.sum(axis=(0,1))
            # grad_cols = grad_conv @ W_conv.T? Actually grad_cols[b,t,k] = sum_f grad_conv[b,t,f] * W_conv[f,k]
            grad_cols = np.einsum('bdf,fk->bdk', grad_conv, W_conv)  # (B, d, K)

            # No need to backprop further (input is fixed)

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Format: magic, d, num_filters, kernel_size, num_classes
    # then mean[d], std[d], W_conv[F*K], b_conv[F], W_fc[F*C], b_fc[C]
    magic = 0x414E4F43  # 'ANOC'
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, NUM_CLASSES)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_fc.astype("<f4").tobytes() +
        b_fc.astype("<f4").tobytes()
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
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x414E4F43) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], F = hdr[2], K = hdr[3], C = hdr[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int pad = K / 2;
    long expected = 20L + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hdr + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution with padding (zero)
        // We'll compute directly into conv_out (d x F)
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    sum += val * wf[kk];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pool[f] = sum / d;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_fc[f * C + c];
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