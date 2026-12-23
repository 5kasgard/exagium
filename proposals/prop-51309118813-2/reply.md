```hypothesis
Family: label-cnn1 (1D CNN with global average pooling). The anomaly task involves temporal patterns (spikes, level shifts, frequency changes) in 64-sample sinusoids. A small 1D convolutional layer can learn local temporal filters (e.g., edge detectors for spikes, frequency-selective kernels) that a linear model on raw bytes cannot capture. Global average pooling then summarizes the filter responses over time, yielding a compact representation for a final linear classifier. This adds minimal parameters (~1k) and inference cost (one convolution pass + pooling). If dev accuracy does not exceed label-linear by at least 1%, the family fails to justify its complexity.
```
```python
"""label-cnn1: 1D CNN with global average pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: per-byte z-scoring -> Conv1d(K filters, kernel_size S, padding same, ReLU)
-> GlobalAvgPool -> Linear(C classes). Exported as binary weights with normalization params."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, chosen on tuning split last 20% of train.in)
KERNEL_SIZE = 5
NUM_FILTERS = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d = X.shape[1]  # 64
    rng = np.random.default_rng(SEED)

    # Per-byte z-scoring (store mean/std for inference)
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # Model parameters
    # Conv: (K, 1, kernel_size) -> we use (K, kernel_size) since input channels=1
    W_conv = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # Linear after global avg pool: (K, C)
    W_lin = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Padding for same-length convolution
    pad = KERNEL_SIZE // 2
    n = Xn.shape[0]
    t = 0

    def conv_forward(x):  # x: (n, d) -> (n, K, d)
        # x is normalized float32
        n, d = x.shape
        out = np.zeros((n, NUM_FILTERS, d), np.float32)
        x_pad = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
        for k in range(NUM_FILTERS):
            w = W_conv[k]
            for i in range(d):
                out[:, k, i] = np.dot(x_pad[:, i:i+KERNEL_SIZE], w) + b_conv[k]
        return out

    def relu(x):
        return np.maximum(x, 0)

    def global_avg_pool(x):  # (n, K, d) -> (n, K)
        return x.mean(axis=2)

    def linear_forward(x):  # (n, K) -> (n, C)
        return x @ W_lin + b_lin

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx].astype(np.float32)
            yy = y[idx]

            # Forward
            conv_out = conv_forward(xb)
            relu_out = relu(conv_out)
            pooled = global_avg_pool(relu_out)
            logits = linear_forward(pooled)

            # Backward
            g = softmax_grad(logits, yy)  # (b, C)
            # Linear grads
            g_W_lin = pooled.T @ g + L2 * W_lin
            g_b_lin = g.sum(axis=0)
            g_pooled = g @ W_lin.T  # (b, K)

            # Pooling grad (average)
            g_relu = g_pooled[:, :, None] / d  # (b, K, d)

            # ReLU grad
            g_conv = g_relu * (conv_out > 0)

            # Conv grads
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            xb_pad = np.pad(xb, ((0, 0), (pad, pad)), mode='constant')
            for k in range(NUM_FILTERS):
                g_b_conv[k] = g_conv[:, k].sum()
                for i in range(d):
                    g_W_conv[k] += (xb_pad[:, i:i+KERNEL_SIZE].T @ g_conv[:, k, i])

            g_W_conv += L2 * W_conv

            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]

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
    # Magic: 0x434E4E31 ('CNN1')
    # int32: d, kernel_size, num_filters, num_classes
    # float32: mean[d], std[d]
    # float32: W_conv[K][kernel_size], b_conv[K]
    # float32: W_lin[K][C], b_lin[C]
    header = struct.pack("<5i", 0x434E4E31, d, KERNEL_SIZE, NUM_FILTERS, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1).
 * Weights format: magic 0x434E4E31, int32 d, kernel_size, K, C;
 * float32 mean[d], std[d], W_conv[K][kernel_size], b_conv[K], W_lin[K][C], b_lin[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[3], C = hd[4];
    int kernel_size = hd[2];
    if (d != 64 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int pad = kernel_size / 2;
    int conv_out_len = d;  // same padding

    // Expected size: header(5*4) + mean[d] + std[d] + W_conv[K*kernel_size] + b_conv[K] + W_lin[K*C] + b_lin[C]
    long expected = 20L + 4L * (2L * d + (long)K * kernel_size + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)K * kernel_size;
    const float *W_lin = b_conv + K;
    const float *b_lin = W_lin + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_buf = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * K * d);
    float *pooled = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            in_buf[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution (same padding)
        for (int f = 0; f < K; f++) {
            const float *w = W_conv + f * kernel_size;
            float bias = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bias;
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) sum += in_buf[idx] * w[kk];
                }
                conv_out[f * d + t] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[f * d + t];
            pooled[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < K; f++) sum += pooled[f] * W_lin[f * C + c];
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