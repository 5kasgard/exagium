```hypothesis
Family: label-cnn1d – a tiny 1D CNN (8 filters, kernel 3, global average pooling, linear head).  
Why: anomalies are local temporal patterns (spike, level shift, frequency change) that are translation-invariant; weight sharing across 64 time steps captures them with far fewer parameters than per-position embeddings, and inference is just a few hundred multiply-adds.  
Fail: if dev accuracy does not exceed label-linear, or if CPU cost per item is higher.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
NUM_FILTERS = 8
KERNEL_SIZE = 3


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
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # per-position mean/std of raw byte values
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    X = (X_bytes.astype(np.float32) - mean) / std  # (n, 64)

    # Xavier init for conv
    limit = math.sqrt(6.0 / (KERNEL_SIZE * 1 + NUM_FILTERS))
    conv_w = rng.uniform(-limit, limit, (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)

    # Xavier init for fc
    limit2 = math.sqrt(6.0 / (NUM_FILTERS + C))
    fc_w = rng.uniform(-limit2, limit2, (C, NUM_FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    num_epochs = min(EPOCHS, math.ceil(600000 / n))
    for _ in range(num_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = x_batch.shape[0]

            # pad for convolution (padding=1)
            x_pad = np.pad(x_batch, ((0, 0), (1, 1)), mode='constant')
            conv_out = np.zeros((B, 64, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                w = conv_w[f]
                b = conv_b[f]
                conv_out[:, :, f] = (x_pad[:, 0:64] * w[0] +
                                     x_pad[:, 1:65] * w[1] +
                                     x_pad[:, 2:66] * w[2]) + b
            conv_out = np.maximum(conv_out, 0)

            pooled = conv_out.mean(axis=1)  # (B, NUM_FILTERS)
            logits = pooled @ fc_w.T + fc_b  # (B, C)

            # softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            grad_logits = probs / B

            grad_fc_w = grad_logits.T @ pooled + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)

            grad_pooled = grad_logits @ fc_w  # (B, NUM_FILTERS)
            grad_conv_out = grad_pooled[:, None, :] / 64.0
            grad_conv_out *= (conv_out > 0)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                g = grad_conv_out[:, :, f]
                grad_conv_b[f] = g.sum()
                grad_conv_w[f, 0] = (g * x_pad[:, 0:64]).sum()
                grad_conv_w[f, 1] = (g * x_pad[:, 1:65]).sum()
                grad_conv_w[f, 2] = (g * x_pad[:, 2:66]).sum()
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

    # save weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, C, NUM_FILTERS, KERNEL_SIZE)
    data = header
    data += mean.astype("<f4").tobytes()
    data += std.astype("<f4").tobytes()
    data += conv_w.astype("<f4").tobytes()
    data += conv_b.astype("<f4").tobytes()
    data += fc_w.astype("<f4").tobytes()
    data += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(data)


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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], num_filters = hd[3], kernel_size = hd[4];
    if (d != 64 || C != 2 || num_filters != 8 || kernel_size != 3) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3;
    }
    long expected = 20
                    + (long)d * 4 * 2
                    + (long)num_filters * kernel_size * 4
                    + (long)num_filters * 4
                    + (long)C * num_filters * 4
                    + (long)C * 4;
    if (nw != expected) {
        fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected);
        return 3;
    }
    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *conv_w = ptr; ptr += num_filters * kernel_size;
    const float *conv_b = ptr; ptr += num_filters;
    const float *fc_w = ptr; ptr += C * num_filters;
    const float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pooled[8];
    float fc_scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float input[64];
        for (int j = 0; j < d; j++) {
            input[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int f = 0; f < num_filters; f++) pooled[f] = 0.0f;

        for (int f = 0; f < num_filters; f++) {
            const float *w = conv_w + f * kernel_size;
            float b = conv_b[f];
            float sum_pool = 0.0f;
            for (int t = 0; t < d; t++) {
                float val = b;
                if (t - 1 >= 0) val += w[0] * input[t - 1];
                val += w[1] * input[t];
                if (t + 1 < d) val += w[2] * input[t + 1];
                if (val > 0.0f) sum_pool += val;
            }
            pooled[f] = sum_pool / d;
        }

        for (int c = 0; c < C; c++) {
            float score = fc_b[c];
            for (int f = 0; f < num_filters; f++) {
                score += fc_w[c * num_filters + f] * pooled[f];
            }
            fc_scores[c] = score;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (fc_scores[c] > fc_scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```