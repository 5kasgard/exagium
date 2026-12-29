```hypothesis
A tiny 1D CNN (8 filters, kernel=3, global average pooling, linear head) adds non-linear temporal feature extraction
while staying extremely small (716 B weights). It should detect spikes, level shifts, and frequency changes better than
a linear model. Failure: dev accuracy ≤ label-linear or inference cost > 10k instructions/item.
```
```python
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FILTERS, KERNEL_SIZE, PADDING = 8, 3, 1
INPUT_LEN, NUM_CLASSES = 64, 2
MAGIC = 0x434E4E31  # "CNN1" little-endian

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
    assert d == INPUT_LEN
    C = card["classes"]
    assert C == NUM_CLASSES

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std

    fan_in = KERNEL_SIZE
    conv_weight = rng.normal(0, math.sqrt(2.0 / fan_in), size=(N_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_bias = np.zeros(N_FILTERS, dtype=np.float32)
    linear_weight = rng.normal(0, math.sqrt(2.0 / N_FILTERS), size=(NUM_CLASSES, N_FILTERS)).astype(np.float32)
    linear_bias = np.zeros(NUM_CLASSES, dtype=np.float32)

    params = [conv_weight, conv_bias, linear_weight, linear_bias]
    state_m = [np.zeros_like(p) for p in params]
    state_v = [np.zeros_like(p) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]
            B = x_batch.shape[0]

            x_pad = np.pad(x_batch, ((0,0), (PADDING, PADDING)), mode='constant')
            windows = sliding_window_view(x_pad, KERNEL_SIZE, axis=1)  # (B, 64, 3)
            conv_out = np.tensordot(windows, conv_weight, axes=([2],[1])) + conv_bias  # (B, 64, 8)
            relu_out = np.maximum(conv_out, 0)
            gap_out = relu_out.mean(axis=1)  # (B, 8)
            logits = gap_out @ linear_weight.T + linear_bias  # (B, 2)

            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            grad_linear_weight = grad_logits.T @ gap_out + L2 * linear_weight
            grad_linear_bias = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ linear_weight

            grad_relu = grad_gap[:, np.newaxis, :] / INPUT_LEN
            grad_conv = grad_relu * (conv_out > 0)

            grad_conv_weight = np.tensordot(grad_conv, windows, axes=([0,1],[0,1])) + L2 * conv_weight
            grad_conv_bias = grad_conv.sum(axis=(0,1))

            grads = [grad_conv_weight, grad_conv_bias, grad_linear_weight, grad_linear_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state_m[i], state_v[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<I", MAGIC)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_weight.astype("<f4").tobytes()
    out += conv_bias.astype("<f4").tobytes()
    out += linear_weight.astype("<f4").tobytes()
    out += linear_bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | (wb[1]<<8) | (wb[2]<<16) | ((uint32_t)wb[3]<<24);
    if (magic != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }

    const int INPUT_LEN = 64, N_FILTERS = 8, KERNEL_SIZE = 3, NUM_CLASSES = 2;
    size_t expected = 4 + INPUT_LEN*4*2 + N_FILTERS*KERNEL_SIZE*4 + N_FILTERS*4 + NUM_CLASSES*N_FILTERS*4 + NUM_CLASSES*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(wb + 4);
    const float *mean = ptr; ptr += INPUT_LEN;
    const float *std = ptr; ptr += INPUT_LEN;
    const float *conv_weight = ptr; ptr += N_FILTERS * KERNEL_SIZE;
    const float *conv_bias = ptr; ptr += N_FILTERS;
    const float *linear_weight = ptr; ptr += NUM_CLASSES * N_FILTERS;
    const float *linear_bias = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float x_norm[INPUT_LEN];
    float conv_out[INPUT_LEN][N_FILTERS];
    float gap_out[N_FILTERS];
    float scores[NUM_CLASSES];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != INPUT_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, INPUT_LEN); return 3; }

        for (int j = 0; j < INPUT_LEN; j++)
            x_norm[j] = (xi[j] - mean[j]) / std[j];

        for (int f = 0; f < N_FILTERS; f++) {
            const float *w = conv_weight + f * KERNEL_SIZE;
            float bias = conv_bias[f];
            for (int t = 0; t < INPUT_LEN; t++) {
                float sum = bias;
                for (int kk = 0; kk < KERNEL_SIZE; kk++) {
                    int idx = t + kk - 1;
                    if (idx >= 0 && idx < INPUT_LEN)
                        sum += x_norm[idx] * w[kk];
                }
                conv_out[t][f] = sum;
            }
        }

        for (int f = 0; f < N_FILTERS; f++) {
            float sum = 0.0f;
            for (int t = 0; t < INPUT_LEN; t++) {
                float v = conv_out[t][f];
                if (v < 0) v = 0.0f;
                sum += v;
            }
            gap_out[f] = sum / INPUT_LEN;
        }

        for (int c = 0; c < NUM_CLASSES; c++) {
            float sum = linear_bias[c];
            const float *lw = linear_weight + c * N_FILTERS;
            for (int f = 0; f < N_FILTERS; f++)
                sum += gap_out[f] * lw[f];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < NUM_CLASSES; c++)
            if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```