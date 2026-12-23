```hypothesis
Family: label-conv1d (1D convolution + global max-pooling + linear).
Why: Anomalies are local (spike) or spectral (frequency change); a small convnet with kernel 5 captures local shape
changes and via max-pooling aggregates over time. It adds only ~1K parameters and a few hundred FLOPs per item,
so it should beat linear on accuracy with minimal CPU cost.
Failure: If dev accuracy <= label-linear or CPU cost per item > 2x label-linear.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on tuning split)
K = 8
KERNEL_SIZE = 5
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50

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

    # Per-position normalization
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std

    # Model parameters
    rng = np.random.default_rng(SEED)
    # Conv weights: (K, KERNEL_SIZE)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), size=(K, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(K, dtype=np.float32)
    # Linear weights: (K, 2)
    W_lin = rng.normal(0, math.sqrt(2.0 / K), size=(K, 2)).astype(np.float32)
    b_lin = np.zeros(2, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(x_batch):
        # x_batch: (B, 64)
        B = x_batch.shape[0]
        # Conv + ReLU + GlobalMaxPool
        pooled = np.zeros((B, K), dtype=np.float32)
        for f in range(K):
            max_vals = np.full(B, -np.inf, dtype=np.float32)
            for pos in range(d - KERNEL_SIZE + 1):
                conv_sum = b_conv[f]
                for k in range(KERNEL_SIZE):
                    conv_sum += x_batch[:, pos + k] * W_conv[f, k]
                # ReLU
                conv_sum = np.maximum(conv_sum, 0)
                # Max over time
                max_vals = np.maximum(max_vals, conv_sum)
            pooled[:, f] = max_vals
        # Linear
        logits = pooled @ W_lin + b_lin  # (B, 2)
        return logits, pooled

    def softmax_cross_entropy(logits, y_batch):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y_batch)), y_batch] + 1e-12).mean()
        # Gradient of loss w.r.t logits
        grad = probs.copy()
        grad[np.arange(len(y_batch)), y_batch] -= 1.0
        grad /= len(y_batch)
        return loss, grad

    # Training loop
    indices = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, n, BATCH):
            idx = indices[start:start+BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]
            logits, pooled = forward(x_batch)
            loss, grad_logits = softmax_cross_entropy(logits, y_batch)

            # Backprop
            # Linear grad
            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            # Pooled grad
            grad_pooled = grad_logits @ W_lin.T  # (B, K)
            # Conv grad (through max pooling and ReLU)
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(K):
                # Compute conv for all positions for this filter
                conv_vals = np.zeros((len(idx), d - KERNEL_SIZE + 1), dtype=np.float32)
                for pos in range(d - KERNEL_SIZE + 1):
                    s = b_conv[f]
                    for k in range(KERNEL_SIZE):
                        s += x_batch[:, pos + k] * W_conv[f, k]
                    conv_vals[:, pos] = s
                # ReLU
                conv_relu = np.maximum(conv_vals, 0)
                # Find max position per sample
                max_pos = np.argmax(conv_relu, axis=1)
                # Gradient flows only to max position where ReLU > 0
                for b in range(len(idx)):
                    pos = max_pos[b]
                    if conv_relu[b, pos] > 0:
                        grad_b_conv[f] += grad_pooled[b, f]
                        for k in range(KERNEL_SIZE):
                            grad_W_conv[f, k] += grad_pooled[b, f] * x_batch[b, pos + k]
            # Add L2 to conv weights
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # After training, write weights
    # Format: magic, K, kernel_size, input_len, num_classes, means[64], stds[64], W_conv[K][kernel_size], b_conv[K], W_lin[K][2], b_lin[2]
    magic = 0x434F4E56  # 'CONV'
    out = struct.pack("<5i", magic, K, KERNEL_SIZE, d, 2)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int K = hd[1];
    int kernel_size = hd[2];
    int d = hd[3];
    int C = hd[4];
    if (C != 2 || d != 64) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // Pointers to data after header (5 int32 = 20 bytes)
    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *W_conv = ptr; ptr += K * kernel_size;
    float *b_conv = ptr; ptr += K;
    float *W_lin = ptr; ptr += K * C;
    float *b_lin = ptr; ptr += C;

    // Validate size
    long expected = 20 + (long)(d + d + K * kernel_size + K + K * C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv + ReLU + GlobalMaxPool
        for (int f = 0; f < K; f++) {
            float max_val = -INFINITY;
            for (int p = 0; p <= d - kernel_size; p++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += x_norm[p + kk] * W_conv[f * kernel_size + kk];
                }
                if (sum > max_val) max_val = sum;
            }
            // ReLU
            pooled[f] = max_val > 0.0f ? max_val : 0.0f;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < K; f++) {
                sum += pooled[f] * W_lin[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```