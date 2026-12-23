```hypothesis
Family "label-cnn1d": a 1D CNN with 8 filters (kernel 5), global max-pooling, and a linear head.
The 64-sample windows are quantized sinusoids; anomalies (spike, level shift, frequency change) are local patterns that convolution detects with translation invariance.
A linear model needs O(64) weights per pattern; the CNN shares 5 weights across positions, giving better sample efficiency.
If dev accuracy does not exceed label-linear by ≥1%, the family does not justify its complexity.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
NUM_FILTERS = 8
KERNEL_SIZE = 5
INPUT_LEN = 64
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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == INPUT_LEN
    assert C == NUM_CLASSES

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize bytes to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5

    # Last 20% for validation (tuning split)
    val_size = n // 5
    train_size = n - val_size
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:], y[train_size:]

    rng = np.random.default_rng(SEED)

    # Initialize weights
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, NUM_CLASSES)).astype(np.float32)
    fc_b = np.zeros(NUM_CLASSES, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(x_batch):
        B = x_batch.shape[0]
        out_len = d - KERNEL_SIZE + 1
        conv_out = np.zeros((B, NUM_FILTERS, out_len), dtype=np.float32)
        for f in range(NUM_FILTERS):
            for i in range(out_len):
                conv_out[:, f, i] = np.dot(x_batch[:, i:i+KERNEL_SIZE], conv_w[f]) + conv_b[f]
        relu_out = np.maximum(conv_out, 0)
        pool_out = np.max(relu_out, axis=2)
        logits = pool_out @ fc_w + fc_b
        return logits, pool_out, relu_out, conv_out

    def loss_and_grad(logits, y_batch):
        B = logits.shape[0]
        logits_max = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        grad_logits = probs.copy()
        grad_logits[np.arange(B), y_batch] -= 1.0
        grad_logits /= B
        return loss, grad_logits

    def backward(grad_logits, pool_out, relu_out, conv_out, x_batch):
        B = x_batch.shape[0]
        out_len = d - KERNEL_SIZE + 1
        grad_fc_w = pool_out.T @ grad_logits
        grad_fc_b = np.sum(grad_logits, axis=0)
        grad_pool = grad_logits @ fc_w.T
        grad_relu = np.zeros_like(relu_out)
        for b in range(B):
            for f in range(NUM_FILTERS):
                max_idx = np.argmax(relu_out[b, f])
                grad_relu[b, f, max_idx] = grad_pool[b, f]
        grad_conv = grad_relu * (conv_out > 0)
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        for f in range(NUM_FILTERS):
            for i in range(out_len):
                grad_conv_b[f] += np.sum(grad_conv[:, f, i])
                for k in range(KERNEL_SIZE):
                    grad_conv_w[f, k] += np.dot(grad_conv[:, f, i], x_batch[:, i+k])
        grad_conv_w += L2 * conv_w
        grad_fc_w += L2 * fc_w
        return grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b

    for epoch in range(EPOCHS):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_train[idx]
            y_batch = y_train[idx]
            logits, pool_out, relu_out, conv_out = forward(x_batch)
            loss, grad_logits = loss_and_grad(logits, y_batch)
            grads = backward(grad_logits, pool_out, relu_out, conv_out, x_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights: magic, d, num_filters, kernel_size, num_classes, then floats
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, NUM_CLASSES)
    weight_bytes = header
    weight_bytes += conv_w.astype("<f4").tobytes()
    weight_bytes += conv_b.astype("<f4").tobytes()
    weight_bytes += fc_w.astype("<f4").tobytes()
    weight_bytes += fc_b.astype("<f4").tobytes()

    with open(sys.argv[4], "wb") as f:
        f.write(weight_bytes)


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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1];
    int num_filters = hd[2];
    int kernel_size = hd[3];
    int num_classes = hd[4];
    if (num_classes < 1 || num_classes > 256) { fprintf(stderr, "bad num_classes\n"); return 3; }
    int out_len = d - kernel_size + 1;
    long expected_floats = (long)num_filters * kernel_size + num_filters + (long)num_filters * num_classes + num_classes;
    if (nw != 20 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *weights = (float *)(hd + 5);
    float *conv_w = weights;
    float *conv_b = conv_w + (long)num_filters * kernel_size;
    float *fc_w = conv_b + num_filters;
    float *fc_b = fc_w + (long)num_filters * num_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = (float *)malloc(sizeof(float) * num_filters * out_len);
    float *pool_out = (float *)malloc(sizeof(float) * num_filters);
    float *logits = (float *)malloc(sizeof(float) * num_classes);
    if (!conv_out || !pool_out || !logits) { fprintf(stderr, "malloc failed\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float xf[64];
        for (int j = 0; j < d; j++) {
            xf[j] = (xi[j] - 127.5f) / 127.5f;
        }

        for (int f = 0; f < num_filters; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += xf[t + kk] * conv_w[f * kernel_size + kk];
                }
                float relu = sum > 0 ? sum : 0;
                conv_out[f * out_len + t] = relu;
                if (relu > max_val) max_val = relu;
            }
            pool_out[f] = max_val;
        }

        for (int c = 0; c < num_classes; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pool_out[f] * fc_w[f * num_classes + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(conv_out);
    free(pool_out);
    free(logits);
    return 0;
}
```