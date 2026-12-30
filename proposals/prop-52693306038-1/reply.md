```hypothesis
Family: label-cnn1d – a tiny 1D CNN with per-position z-scoring, 8 filters of kernel 3, global max pooling, and a linear head.
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a small CNN captures them better than a bag-of-bytes linear model. Per-position normalization handles the sinusoid’s non-stationarity. The model has ~180 parameters, so inference is a few hundred FLOPs per record.
Failure signal: Dev accuracy ≤ label-linear (or similar accuracy but higher CPU cost).
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(8 filters, kernel=3, valid) -> ReLU -> GlobalMaxPool -> Linear(2).
Training: Adam, lr=1e-3, L2=1e-4, batch=64, epochs=50, seed=1. Deterministic.
Weights format (little-endian):
  int32 magic=0x434E4E31, d, num_filters, kernel_size
  float32 mean[d], std[d]
  float32 conv_W[num_filters][kernel_size], conv_b[num_filters]
  float32 linear_W[num_filters][2], linear_b[2]
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on last 20% of train.in)
NUM_FILTERS = 8
KERNEL_SIZE = 3
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
SEED = 1
VAL_SPLIT = 0.2  # last 20% for validation (not used for early stopping, just fixed)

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
    C = card["classes"]
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split: first 80% train, last 20% validation (by file order)
    split = int(n * (1 - VAL_SPLIT))
    X_train, y_train = X[:split], y[:split]
    # X_val, y_val = X[split:], y[split:]  # not used for training decisions, but could be for monitoring

    # Per-position z-scoring on training set
    rng = np.random.default_rng(SEED)
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std < 1e-8] = 1.0

    def normalize(X_raw):
        return ((X_raw.astype(np.float32) - mean) / std)

    X_train_n = normalize(X_train)

    # Model parameters (float32)
    # Conv: (num_filters, kernel_size)
    conv_W = (rng.standard_normal((NUM_FILTERS, KERNEL_SIZE), dtype=np.float32)
              * np.sqrt(2.0 / KERNEL_SIZE))
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    # Linear: (num_filters, 2)
    linear_W = (rng.standard_normal((NUM_FILTERS, 2), dtype=np.float32)
                * np.sqrt(2.0 / NUM_FILTERS))
    linear_b = np.zeros(2, dtype=np.float32)

    params = [conv_W, conv_b, linear_W, linear_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    out_len = d - KERNEL_SIZE + 1  # 62

    def forward_batch(x_batch):
        """x_batch: (B, d) normalized float32. Returns logits (B, 2), and cache for backward."""
        B = x_batch.shape[0]
        # Conv + ReLU: (B, num_filters, out_len)
        conv_out = np.zeros((B, NUM_FILTERS, out_len), dtype=np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, f, :] += x_batch[:, k:k+out_len] * conv_W[f, k]
            conv_out[:, f, :] += conv_b[f]
        relu_out = np.maximum(conv_out, 0.0)
        # Global max pool over time: (B, num_filters)
        pool_out = relu_out.max(axis=2)
        # Linear
        logits = pool_out @ linear_W + linear_b
        return logits, (x_batch, conv_out, relu_out, pool_out)

    def loss_and_grad(logits, y_batch, cache):
        B = logits.shape[0]
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Loss (not needed for grad, but for monitoring)
        # loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # Gradient on logits
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        x_batch, conv_out, relu_out, pool_out = cache

        # Linear gradients
        dlinear_W = pool_out.T @ dlogits
        dlinear_b = dlogits.sum(axis=0)
        dpool_out = dlogits @ linear_W.T  # (B, num_filters)

        # Pooling gradients (max pool)
        drelu_out = np.zeros_like(relu_out)
        for b in range(B):
            for f in range(NUM_FILTERS):
                max_pos = np.argmax(relu_out[b, f])
                drelu_out[b, f, max_pos] = dpool_out[b, f]

        # ReLU gradients
        dconv_out = drelu_out * (conv_out > 0)

        # Conv gradients
        dconv_W = np.zeros_like(conv_W)
        dconv_b = np.zeros_like(conv_b)
        for f in range(NUM_FILTERS):
            dconv_b[f] = dconv_out[:, f, :].sum()
            for k in range(KERNEL_SIZE):
                dconv_W[f, k] = (x_batch[:, k:k+out_len] * dconv_out[:, f, :]).sum()

        # L2 regularization gradients
        dconv_W += L2 * conv_W
        dlinear_W += L2 * linear_W

        return [dconv_W, dconv_b, dlinear_W, dlinear_b]

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_train_n[idx]
            y_batch = y_train[idx]
            logits, cache = forward_batch(x_batch)
            grads = loss_and_grad(logits, y_batch, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<4i", magic, d, NUM_FILTERS, KERNEL_SIZE)
    # Order: mean[d], std[d], conv_W[num_filters][kernel_size], conv_b[num_filters], linear_W[num_filters][2], linear_b[2]
    weights_bytes = (
        mean.tobytes() +
        std.tobytes() +
        conv_W.tobytes() +
        conv_b.tobytes() +
        linear_W.tobytes() +
        linear_b.tobytes()
    )
    open(sys.argv[4], "wb").write(header + weights_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, num_filters, kernel_size
 *   float32 mean[d], std[d]
 *   float32 conv_W[num_filters][kernel_size], conv_b[num_filters]
 *   float32 linear_W[num_filters][2], linear_b[2]
 */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3];
    if (d != 64 || num_filters != 8 || kernel_size != 3) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int out_len = d - kernel_size + 1;  // 62
    int C = 2;

    // Expected weight size in bytes
    long expected = 16
        + 4L * d * 2                       // mean, std
        + 4L * num_filters * kernel_size   // conv_W
        + 4L * num_filters                 // conv_b
        + 4L * num_filters * C             // linear_W
        + 4L * C;                          // linear_b
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *conv_W = ptr; ptr += num_filters * kernel_size;
    const float *conv_b = ptr; ptr += num_filters;
    const float *linear_W = ptr; ptr += num_filters * C;
    const float *linear_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * num_filters * out_len);
    float *pool_out = malloc(sizeof(float) * num_filters);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv + ReLU
        for (int f = 0; f < num_filters; f++) {
            const float *w = conv_W + f * kernel_size;
            float b = conv_b[f];
            float *out = conv_out + f * out_len;
            for (int p = 0; p < out_len; p++) {
                float sum = b;
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += w[kk] * norm[p + kk];
                }
                out[p] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int f = 0; f < num_filters; f++) {
            float maxv = -1e30f;
            const float *out = conv_out + f * out_len;
            for (int p = 0; p < out_len; p++) {
                if (out[p] > maxv) maxv = out[p];
            }
            pool_out[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pool_out[f] * linear_W[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }

    free(norm); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```