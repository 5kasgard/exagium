```hypothesis
Family: label-1dcnn (1D convolutional network with global max pooling).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear model cannot capture. A small CNN with 16 filters of kernel size 5 learns shift-invariant detectors, and max pooling aggregates the strongest response. This adds only ~5k multiply-adds per item (64×16×5) and ~1k weights, so inference stays fast.
Failure signal: Dev accuracy ≤ label-linear baseline, indicating the anomalies are not localizable by 5-wide kernels or the linear model already suffices.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
NUM_FILTERS = 16
KERNEL_SIZE = 5
PAD = KERNEL_SIZE // 2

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

    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std

    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), size=(NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), size=(NUM_FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    t = 0
    num_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(num_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]
            B = x_batch.shape[0]

            x_pad = np.pad(x_batch, ((0,0),(PAD,PAD)), mode='constant')
            conv_out = np.zeros((B, NUM_FILTERS, d), np.float32)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    conv_out[:, f, :] += conv_w[f, k] * x_pad[:, k:k+d]
            conv_out += conv_b[None, :, None]
            np.maximum(conv_out, 0, out=conv_out)

            argmax = conv_out.argmax(axis=2)
            pooled = conv_out[np.arange(B)[:,None], np.arange(NUM_FILTERS), argmax]

            logits = pooled @ fc_w + fc_b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            grad_logits = probs / B

            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w.T

            grad_conv = np.zeros_like(conv_out)
            grad_conv[np.arange(B)[:,None], np.arange(NUM_FILTERS), argmax] = grad_pooled
            grad_conv[conv_out == 0] = 0

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0,2))
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_conv_w[f, k] = np.sum(grad_conv[:, f, :] * x_pad[:, k:k+d])
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E4431
    header = struct.pack("<6i", magic, d, NUM_FILTERS, KERNEL_SIZE, NUM_FILTERS, C)
    out = header
    out += mean.tobytes()
    out += std.tobytes()
    out += conv_w.tobytes()
    out += conv_b.tobytes()
    out += fc_w.tobytes()
    out += fc_b.tobytes()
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
    if (nw < 24 || hd[0] != 0x434E4431) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1];
    int num_filters = hd[2];
    int kernel_size = hd[3];
    int hidden = hd[4];
    int C = hd[5];
    if (C < 1 || C > 256 || hidden != num_filters) { fprintf(stderr, "bad weights config\n"); return 3; }
    int pad = kernel_size / 2;

    long expected = 24
        + (long)d * 4
        + (long)d * 4
        + (long)num_filters * kernel_size * 4
        + (long)num_filters * 4
        + (long)num_filters * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 6);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)num_filters * kernel_size;
    const float *fc_w = conv_b + num_filters;
    const float *fc_b = fc_w + (long)num_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * num_filters * d);
    float *pooled = malloc(sizeof(float) * num_filters);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int f = 0; f < num_filters; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) {
                        sum += conv_w[f * kernel_size + kk] * norm[idx];
                    }
                }
                conv_out[f * d + t] = sum > 0 ? sum : 0;
            }
        }

        for (int f = 0; f < num_filters; f++) {
            float maxv = -INFINITY;
            for (int t = 0; t < d; t++) {
                float v = conv_out[f * d + t];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pooled[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(norm);
    free(conv_out);
    free(pooled);
    free(logits);
    if (x) free(x);
    free(wb);
    return 0;
}
```