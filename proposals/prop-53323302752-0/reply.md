```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 5, ReLU, global average pooling, linear) on per-position normalized bytes. The sinusoidal structure and localized anomalies (spike, level shift, frequency change) are translation-invariant patterns that convolutions capture better than per-position linear weights. If dev accuracy does not exceed label-linear by at least 1%, the family fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000
NUM_FILTERS = 8
KERNEL_SIZE = 5
PAD = (KERNEL_SIZE - 1) // 2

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
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64
    n = X_bytes.shape[0]

    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std
    X_padded = np.pad(X_norm, ((0,0), (PAD, PAD)), mode='constant')

    rng = np.random.default_rng(SEED)
    fan_in_conv = KERNEL_SIZE
    scale_conv = math.sqrt(2.0 / fan_in_conv)
    W_conv = (rng.normal(0, scale_conv, (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, dtype=np.float32)
    fan_in_lin = NUM_FILTERS
    fan_out_lin = C
    scale_lin = math.sqrt(6.0 / (fan_in_lin + fan_out_lin))
    W_lin = (rng.normal(0, scale_lin, (NUM_FILTERS, C))).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X_padded[idx]
            y_batch = y[idx]

            conv_out = np.zeros((len(idx), 64, NUM_FILTERS), dtype=np.float32)
            for pos in range(64):
                window = x_batch[:, pos:pos+KERNEL_SIZE]
                conv_out[:, pos, :] = window @ W_conv.T + b_conv
            relu_out = np.maximum(conv_out, 0)
            pool = relu_out.mean(axis=1)
            logits = pool @ W_lin + b_lin

            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(y_batch)), y_batch] -= 1.0
            grad_logits /= len(y_batch)

            grad_W_lin = pool.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T
            grad_relu = np.repeat(grad_pool[:, np.newaxis, :], 64, axis=1) / 64.0
            grad_conv = grad_relu * (conv_out > 0)

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for pos in range(64):
                window = x_batch[:, pos:pos+KERNEL_SIZE]
                grad_W_conv += window.T @ grad_conv[:, pos, :]
                grad_b_conv += grad_conv[:, pos, :].sum(axis=0)
            grad_W_conv += L2 * W_conv
            grad_W_conv = grad_W_conv.T

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E3144
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    data = bytearray()
    data.extend(mean.astype("<f4").tobytes())
    data.extend(std.astype("<f4").tobytes())
    data.extend(W_conv.astype("<f4").tobytes())
    data.extend(b_conv.astype("<f4").tobytes())
    data.extend(W_lin.astype("<f4").tobytes())
    data.extend(b_lin.astype("<f4").tobytes())

    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(data)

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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E3144) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int PAD = (K - 1) / 2;
    int padded_len = d + 2 * PAD;
    long expected_floats = 64 + 64 + (long)F * K + F + (long)F * C + C;
    if (nw != 20 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *fp = (float *)(wb + 20);
    float *mean = fp; fp += 64;
    float *std = fp; fp += 64;
    float *W_conv = fp; fp += F * K;
    float *b_conv = fp; fp += F;
    float *W_lin = fp; fp += F * C;
    float *b_lin = fp;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *padded = malloc(padded_len * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            padded[PAD + j] = (xi[j] - mean[j]) / std[j];
        }
        for (int j = 0; j < PAD; j++) {
            padded[j] = 0.0f;
            padded[PAD + d + j] = 0.0f;
        }

        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float b = b_conv[f];
            for (int p = 0; p < d; p++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += padded[p + kk] * w[kk];
                }
                conv_out[p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) {
                sum += conv_out[p * F + f];
            }
            pool[f] = sum / d;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pool[f] * W_lin[f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(padded);
    free(conv_out);
    free(pool);
    free(logits);
    free(wb);
    if (x) free(x);
    return 0;
}
```