```hypothesis
Family: label-cnn1d (1D convolutional net with global max pooling).  
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that convolutions can detect with shared filters; max pooling aggregates evidence across time.  
Failure: If dev accuracy ≤ label-linear (≈90%) or inference cost > 2× linear.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
KERNEL_SIZE = 5
NUM_FILTERS = 8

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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std
    Xn = Xn[:, :, None]

    fan_in = KERNEL_SIZE * 1
    W_conv = (rng.normal(0, math.sqrt(2.0 / fan_in), (KERNEL_SIZE, NUM_FILTERS))).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    fan_in_lin = NUM_FILTERS
    W_lin = (rng.normal(0, math.sqrt(2.0 / fan_in_lin), (NUM_FILTERS, C))).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    N = Xn.shape[0]
    steps_per_epoch = math.ceil(N / BATCH)
    total_steps = min(MAX_EPOCHS, math.ceil(600000 / N)) * steps_per_epoch

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x_batch = Xn[idx]
            y_batch = y[idx]
            B = x_batch.shape[0]

            conv_out = np.zeros((B, d, NUM_FILTERS), np.float32)
            half = KERNEL_SIZE // 2
            for i in range(d):
                for k in range(KERNEL_SIZE):
                    pos = i - half + k
                    if 0 <= pos < d:
                        x_window = x_batch[:, pos, 0]
                    else:
                        x_window = np.zeros(B, np.float32)
                    conv_out[:, i, :] += x_window[:, None] * W_conv[k, :]
            conv_out += b_conv
            relu_out = np.maximum(conv_out, 0)
            pooled = np.max(relu_out, axis=1)
            logits = pooled @ W_lin + b_lin

            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
            grad_b_lin = np.sum(grad_logits, axis=0)
            grad_pooled = grad_logits @ W_lin.T

            max_indices = np.argmax(relu_out, axis=1)
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(NUM_FILTERS):
                    grad_relu[b, max_indices[b, f], f] = grad_pooled[b, f]
            grad_conv = grad_relu * (conv_out > 0)

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.sum(grad_conv, axis=(0,1))
            for i in range(d):
                for k in range(KERNEL_SIZE):
                    pos = i - half + k
                    if 0 <= pos < d:
                        x_window = x_batch[:, pos, 0]
                    else:
                        x_window = np.zeros(B, np.float32)
                    grad_W_conv[k, :] += x_window[:, None].T @ grad_conv[:, i, :]
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, KERNEL_SIZE, NUM_FILTERS, C)
    body = header
    body += mean.astype("<f4").tobytes()
    body += std.astype("<f4").tobytes()
    body += W_conv.astype("<f4").tobytes()
    body += b_conv.astype("<f4").tobytes()
    body += W_lin.astype("<f4").tobytes()
    body += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(body)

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
    int kernel_size = hd[2];
    int num_filters = hd[3];
    int C = hd[4];
    if (C < 1 || C > 256 || d != 64 || kernel_size != 5 || num_filters != 8) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 20L + 4L*d*2 + 4L*kernel_size*num_filters + 4L*num_filters + 4L*num_filters*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_weight = std + d;
    const float *conv_bias = conv_weight + kernel_size * num_filters;
    const float *linear_weight = conv_bias + num_filters;
    const float *linear_bias = linear_weight + num_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * d * num_filters);
    float *pooled = malloc(sizeof(float) * num_filters);
    float *logits = malloc(sizeof(float) * C);
    float *input_norm = malloc(sizeof(float) * d);

    int half = kernel_size / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            input_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int p = 0; p < d; p++) {
            for (int f = 0; f < num_filters; f++) {
                float sum = conv_bias[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = p - half + kk;
                    if (idx >= 0 && idx < d) {
                        sum += input_norm[idx] * conv_weight[kk * num_filters + f];
                    }
                }
                conv_out[p * num_filters + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        for (int f = 0; f < num_filters; f++) {
            float maxv = conv_out[f];
            for (int p = 1; p < d; p++) {
                float v = conv_out[p * num_filters + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        for (int c = 0; c < C; c++) {
            float sum = linear_bias[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pooled[f] * linear_weight[f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```