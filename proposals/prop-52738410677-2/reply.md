```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 3, global average pooling, linear head) exploits local temporal patterns (spikes, level shifts, frequency changes) that per-position linear models miss. With ~50 parameters it should exceed label-linear accuracy on this sinusoidal anomaly task at similar CPU cost (≈2k FLOPs/item). If dev accuracy does not improve by ≥0.5% over label-linear, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
N_FILTERS = 8
KERNEL_SIZE = 3
CLASSES = 2
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
SAMPLES = 600000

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
    n, d = X.shape
    assert d == 64 and card["classes"] == 2

    # Normalize to [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (n, 64)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    # Conv weights: (n_filters, kernel_size)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), size=(N_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, dtype=np.float32)
    # Dense weights: (n_filters, classes)
    W_dense = rng.normal(0, math.sqrt(2.0 / N_FILTERS), size=(N_FILTERS, CLASSES)).astype(np.float32)
    b_dense = np.zeros(CLASSES, dtype=np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = Xf[idx]  # (B, 64)
            yy = y[idx]  # (B,)

            # Forward
            B = x.shape[0]
            conv_out = np.zeros((B, N_FILTERS, d), dtype=np.float32)
            for f in range(N_FILTERS):
                w = W_conv[f]  # (3,)
                x_pad = np.pad(x, ((0,0),(1,1)), mode='constant')  # (B, 66)
                for i_pos in range(d):
                    conv_out[:, f, i_pos] = (x_pad[:, i_pos:i_pos+3] * w).sum(axis=1)
                conv_out[:, f, :] += b_conv[f]
            # ReLU
            h = np.maximum(conv_out, 0)
            # Global average pooling
            pooled = h.mean(axis=2)  # (B, N_FILTERS)
            # Dense
            logits = pooled @ W_dense + b_dense  # (B, 2)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, 2)

            # Backprop dense
            grad_W_dense = pooled.T @ grad_logits + L2 * W_dense
            grad_b_dense = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_dense.T  # (B, N_FILTERS)

            # Backprop pooling (average)
            grad_h = grad_pooled[:, :, None] / d  # (B, N_FILTERS, 64)

            # Backprop ReLU
            grad_h[h == 0] = 0

            # Backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            x_pad = np.pad(x, ((0,0),(1,1)), mode='constant')  # (B, 66)
            for f in range(N_FILTERS):
                grad_b_conv[f] = grad_h[:, f, :].sum()
                for k_idx in range(KERNEL_SIZE):
                    x_slice = x_pad[:, k_idx:k_idx+d]  # (B, d)
                    grad_W_conv[f, k_idx] = (x_slice * grad_h[:, f, :]).sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, N_FILTERS, KERNEL_SIZE, CLASSES)
    weight_bytes = b""
    weight_bytes += W_conv.astype("<f4").tobytes()
    weight_bytes += b_conv.astype("<f4").tobytes()
    weight_bytes += W_dense.astype("<f4").tobytes()
    weight_bytes += b_dense.astype("<f4").tobytes()

    with open(sys.argv[4], "wb") as f:
        f.write(header + weight_bytes)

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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1];
    int n_filters = hd[2];
    int kernel_size = hd[3];
    int C = hd[4];
    if (d != 64 || kernel_size != 3 || n_filters != 8 || C != 2) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3; }
    long expected = 20 + (long)n_filters * kernel_size * 4 + n_filters * 4 + (long)n_filters * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)n_filters * kernel_size;
    const float *W_dense = b_conv + n_filters;
    const float *b_dense = W_dense + (long)n_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = (float *)malloc((size_t)n_filters * d * sizeof(float));
    float *pooled = (float *)malloc((size_t)n_filters * sizeof(float));
    float *logits = (float *)malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float xf[64];
        for (int j = 0; j < d; j++) {
            xf[j] = (xi[j] - 127.5f) / 127.5f;
        }

        for (int f = 0; f < n_filters; f++) {
            const float *w = W_conv + f * kernel_size;
            float bias = b_conv[f];
            for (int i_pos = 0; i_pos < d; i_pos++) {
                float sum = bias;
                for (int k_idx = 0; k_idx < kernel_size; k_idx++) {
                    int input_idx = i_pos + k_idx - 1;
                    if (input_idx >= 0 && input_idx < d) {
                        sum += xf[input_idx] * w[k_idx];
                    }
                }
                conv_out[f * d + i_pos] = sum > 0 ? sum : 0;
            }
        }

        for (int f = 0; f < n_filters; f++) {
            float sum = 0;
            for (int i_pos = 0; i_pos < d; i_pos++) {
                sum += conv_out[f * d + i_pos];
            }
            pooled[f] = sum / d;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < n_filters; f++) {
                sum += pooled[f] * W_dense[f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(conv_out);
    free(pooled);
    free(logits);
    return 0;
}
```