```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). The anomaly task requires detecting localized deviations (spikes, level shifts, frequency changes) in 64-sample sinusoidal windows. A small 1D convolutional layer learns local anomaly signatures; global max pooling selects the strongest response per filter, providing translation invariance and non-linearity beyond linear models. This should surpass label-linear accuracy (~0.97) at modest cost. Failure: dev accuracy ≤ label-linear.
```

```python
import json, struct, sys
import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
F = 16          # number of filters
K = 3           # kernel size
LR = 1e-3
BATCH = 64
EPOCHS = 60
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
    d = card["input"]["bytes"]   # 64
    C = card["classes"]          # 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mean) / std   # (n, d)

    # Initialize weights
    # conv_weight: (F, K)
    conv_weight = rng.normal(0, np.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_bias = np.zeros(F, dtype=np.float32)
    # linear_weight: (C, F)
    linear_weight = rng.normal(0, np.sqrt(2.0 / F), size=(C, F)).astype(np.float32)
    linear_bias = np.zeros(C, dtype=np.float32)

    # Adam state
    m_cw, v_cw = np.zeros_like(conv_weight), np.zeros_like(conv_weight)
    m_cb, v_cb = np.zeros_like(conv_bias), np.zeros_like(conv_bias)
    m_lw, v_lw = np.zeros_like(linear_weight), np.zeros_like(linear_weight)
    m_lb, v_lb = np.zeros_like(linear_bias), np.zeros_like(linear_bias)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for start in range(0, n, BATCH):
            idx = order[start:start + BATCH]
            x = X[idx]               # (b, d)
            y_batch = y[idx]
            b = x.shape[0]

            # Pad for convolution (padding=1)
            x_pad = np.pad(x, ((0, 0), (1, 1)), mode='constant')   # (b, d+2)

            # Forward convolution + ReLU
            conv_out = np.zeros((b, d, F), dtype=np.float32)
            for f in range(F):
                w = conv_weight[f]
                for i in range(d):
                    conv_out[:, i, f] = np.dot(x_pad[:, i:i+K], w) + conv_bias[f]
            relu_out = np.maximum(conv_out, 0)

            # Global max pooling (store argmax for backprop)
            argmax = np.argmax(relu_out, axis=1)          # (b, F)
            max_vals = relu_out[np.arange(b)[:, None], argmax, np.arange(F)]  # (b, F)

            # Linear layer
            logits = max_vals @ linear_weight.T + linear_bias   # (b, C)

            # Softmax cross-entropy gradient
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(b), y_batch] -= 1.0
            grad_logits /= b

            # Backprop linear
            grad_lin_w = grad_logits.T @ max_vals          # (C, F)
            grad_lin_b = np.sum(grad_logits, axis=0)       # (C,)
            grad_max_vals = grad_logits @ linear_weight    # (b, F)

            # Backprop max pooling
            grad_relu = np.zeros_like(relu_out)
            for i in range(b):
                for f in range(F):
                    grad_relu[i, argmax[i, f], f] = grad_max_vals[i, f]

            # Backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backprop convolution
            grad_conv_w = np.zeros_like(conv_weight)
            grad_conv_b = np.zeros_like(conv_bias)
            for f in range(F):
                for i in range(d):
                    g = grad_conv[:, i, f]          # (b,)
                    grad_conv_w[f] += g @ x_pad[:, i:i+K]
                grad_conv_b[f] = np.sum(grad_conv[:, :, f])

            # Adam updates
            t += 1
            # conv_weight
            m_cw = beta1 * m_cw + (1 - beta1) * grad_conv_w
            v_cw = beta2 * v_cw + (1 - beta2) * (grad_conv_w ** 2)
            m_hat = m_cw / (1 - beta1 ** t)
            v_hat = v_cw / (1 - beta2 ** t)
            conv_weight -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # conv_bias
            m_cb = beta1 * m_cb + (1 - beta1) * grad_conv_b
            v_cb = beta2 * v_cb + (1 - beta2) * (grad_conv_b ** 2)
            m_hat = m_cb / (1 - beta1 ** t)
            v_hat = v_cb / (1 - beta2 ** t)
            conv_bias -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # linear_weight
            m_lw = beta1 * m_lw + (1 - beta1) * grad_lin_w
            v_lw = beta2 * v_lw + (1 - beta2) * (grad_lin_w ** 2)
            m_hat = m_lw / (1 - beta1 ** t)
            v_hat = v_lw / (1 - beta2 ** t)
            linear_weight -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # linear_bias
            m_lb = beta1 * m_lb + (1 - beta1) * grad_lin_b
            v_lb = beta2 * v_lb + (1 - beta2) * (grad_lin_b ** 2)
            m_hat = m_lb / (1 - beta1 ** t)
            v_hat = v_lb / (1 - beta2 ** t)
            linear_bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights: magic, version, d, C, F, K, then arrays
    magic = 0x434E4E31  # 'CNN1'
    version = 1
    out = struct.pack("<6i", magic, version, d, C, F, K)
    out += mean.tobytes()
    out += std.tobytes()
    out += conv_weight.tobytes()
    out += conv_bias.tobytes()
    out += linear_weight.tobytes()
    out += linear_bias.tobytes()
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
    if (nw < 24 || hd[0] != 0x434E4E31 || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[2], C = hd[3], F = hd[4], K = hd[5];
    if (d != 64 || C != 2 || K != 3) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // Expected size: 24 (header) + d*4 (mean) + d*4 (std) + F*K*4 (conv_w) + F*4 (conv_b) + C*F*4 (lin_w) + C*4 (lin_b)
    long expected = 24 + 4L * (2L * d + (long)F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 6);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *x_norm = malloc(sizeof(float) * d);
    float *x_pad = malloc(sizeof(float) * (d + 2));
    float *conv_out = malloc(sizeof(float) * d * F);
    float *max_vals = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Pad (left and right with 0)
        x_pad[0] = 0.0f;
        memcpy(x_pad + 1, x_norm, d * sizeof(float));
        x_pad[d + 1] = 0.0f;

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += x_pad[t + kk] * w[kk];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling over time
        for (int f = 0; f < F; f++) {
            float m = conv_out[f]; // t=0
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > m) m = v;
            }
            max_vals[f] = m;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += max_vals[f] * lin_w[c * F + f];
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

    free(x_norm); free(x_pad); free(conv_out); free(max_vals); free(logits);
    if (x) free(x);
    free(wb);
    return 0;
}
```