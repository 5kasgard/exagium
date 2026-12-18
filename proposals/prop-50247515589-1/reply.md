```hypothesis
Family: label-cnn1d (tiny 1D CNN for fixed-length byte sequences).
Why: The anomaly task involves temporal patterns (spikes, level shifts, frequency changes) in 64-sample quantized sinusoids. A 1D convolution with few filters captures local temporal structure that per-position linear models miss, while staying extremely fast (≈1k multiply-adds/item). The model uses fixed normalization (no per-position stats), 4 filters of kernel 5, ReLU, global max-pool, and a 2-class linear head.
Failure signal: If dev accuracy ≤ label-linear (≈0.95) or instructions/item ≥ 2× label-linear, the family does not justify its complexity.
```
```python
"""label-cnn1d: Tiny 1D CNN for fixed-size byte-sequence label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Input(64) -> Conv1D(4 filters, kernel=5, padding=2) -> ReLU -> GlobalMaxPool -> Linear(2) -> Softmax.
Fixed normalization: (x - 127.5) / 128.0. Adam lr=1e-2, batch=32, epochs=50, L2=1e-4, seed=1.
Weights format (little-endian): magic=0x434E4E31, d, n_filters, kernel_size, C;
float32 conv_w[n_filters][kernel_size], conv_b[n_filters], fc_w[n_filters][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
N_FILTERS = 4
KERNEL_SIZE = 5
LR = 1e-2
L2 = 1e-4
BATCH = 32
EPOCHS = 50
SEED = 1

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
    assert d == 64
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Fixed normalization to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 128.0  # (n, 64)

    rng = np.random.default_rng(SEED)

    # He initialization for ReLU
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), size=(N_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / N_FILTERS), size=(N_FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute padded input for convolution (pad 2 on each side with zeros)
    # We'll do im2col per batch for efficiency
    pad = KERNEL_SIZE // 2  # 2
    X_pad = np.pad(X, ((0, 0), (pad, pad)), mode='constant')  # (n, 68)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_pad[idx]          # (b, 68)
            yb = y[idx]              # (b,)
            bsz = len(idx)

            # im2col: (b, 64, 5) -> each position gets 5 neighboring values
            # We'll compute conv via loop over filters for clarity (small sizes)
            # Forward
            # Conv: for each filter, slide kernel over 64 positions
            conv_out = np.zeros((bsz, 64, N_FILTERS), np.float32)
            for f in range(N_FILTERS):
                w = conv_w[f]  # (5,)
                # Vectorized over batch and positions
                for p in range(KERNEL_SIZE):
                    conv_out[:, :, f] += xb[:, p:p+64] * w[p]
                conv_out[:, :, f] += conv_b[f]
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max pool over time (axis=1)
            pooled = relu_out.max(axis=1)  # (bsz, N_FILTERS)
            # FC
            logits = pooled @ fc_w + fc_b  # (bsz, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_logits = probs / bsz  # (bsz, C)

            # Backprop
            # FC grads
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w  # (N_FILTERS, C)
            grad_fc_b = grad_logits.sum(axis=0)             # (C,)
            grad_pooled = grad_logits @ fc_w.T              # (bsz, N_FILTERS)

            # Max pool grad: route gradient to max positions
            grad_relu = np.zeros_like(relu_out)
            # Find argmax per filter per sample
            max_pos = relu_out.argmax(axis=1)  # (bsz, N_FILTERS)
            for f in range(N_FILTERS):
                grad_relu[np.arange(bsz), max_pos[:, f], f] = grad_pooled[:, f]

            # ReLU grad
            grad_conv = grad_relu * (conv_out > 0)

            # Conv grads
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(N_FILTERS):
                grad_conv_b[f] = grad_conv[:, :, f].sum()
                for p in range(KERNEL_SIZE):
                    # xb[:, p:p+64] is (bsz, 64), grad_conv[:, :, f] is (bsz, 64)
                    grad_conv_w[f, p] = (xb[:, p:p+64] * grad_conv[:, :, f]).sum()
                grad_conv_w[f] += L2 * conv_w[f]

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # magic, d, n_filters, kernel_size, C
    header = struct.pack("<5i", 0x434E4E31, d, N_FILTERS, KERNEL_SIZE, C)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, n_filters, kernel_size, C;
 *   float conv_w[n_filters][kernel_size], conv_b[n_filters],
 *         fc_w[n_filters][C], fc_b[C]. */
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
    int d = hd[1], n_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || n_filters != 4 || kernel_size != 5 || C != 2) {
        fprintf(stderr, "unexpected architecture params\n"); return 3;
    }
    long expected = 20L + 4L * (n_filters * kernel_size + n_filters + n_filters * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += n_filters * kernel_size;
    const float *conv_b = p; p += n_filters;
    const float *fc_w = p; p += n_filters * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xpad = malloc((d + 4) * sizeof(float));  // 68
    float *conv_out = malloc(d * n_filters * sizeof(float));
    float *pooled = malloc(n_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int pad = kernel_size / 2;  // 2

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and pad with zeros
        for (int j = 0; j < pad; j++) xpad[j] = 0.0f;
        for (int j = 0; j < d; j++) xpad[pad + j] = (xi[j] - 127.5f) / 128.0f;
        for (int j = 0; j < pad; j++) xpad[d + pad + j] = 0.0f;

        // Conv1D + ReLU
        for (int f = 0; f < n_filters; f++) {
            const float *w = conv_w + f * kernel_size;
            float b = conv_b[f];
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int p = 0; p < kernel_size; p++) sum += xpad[t + p] * w[p];
                float val = sum > 0.0f ? sum : 0.0f;
                conv_out[t * n_filters + f] = val;
                if (val > maxv) maxv = val;
            }
            pooled[f] = maxv;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < n_filters; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xpad); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```