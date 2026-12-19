```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 3, ReLU, global average pooling, linear head) should detect local anomalies (spikes, level shifts, frequency changes) better than per-position logistic regression. If dev accuracy does not exceed label-linear, the anomalies are either not local or the linear per-position features already capture them.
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std

    # Initialize weights
    fan_in = KERNEL_SIZE
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    fan_in_fc = NUM_FILTERS
    fc_w = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / fan_in_fc)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    n = X_norm.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]
            yy = y[idx]

            # Forward: conv1d with padding=1
            x_pad = np.pad(x, ((0,0),(1,1)), mode='constant')
            conv_out = np.zeros((x.shape[0], d, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                w = conv_w[f]
                conv_out[:, :, f] = (x_pad[:, 0:d] * w[0] + x_pad[:, 1:d+1] * w[1] + x_pad[:, 2:d+2] * w[2]) + conv_b[f]
            relu_out = np.maximum(conv_out, 0)
            gap = relu_out.mean(axis=1)
            logits = gap @ fc_w + fc_b

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(yy)), yy] -= 1.0
            grad_logits /= len(yy)

            # Backprop
            grad_fc_w = gap.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ fc_w.T
            grad_relu = grad_gap[:, None, :] * (conv_out > 0)
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                g = grad_relu[:, :, f]
                grad_conv_b[f] = g.sum()
                grad_conv_w[f, 0] = (g * x_pad[:, 0:d]).sum() + L2 * conv_w[f, 0]
                grad_conv_w[f, 1] = (g * x_pad[:, 1:d+1]).sum() + L2 * conv_w[f, 1]
                grad_conv_w[f, 2] = (g * x_pad[:, 2:d+2]).sum() + L2 * conv_w[f, 2]

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export: magic, d, C, NF, KS, mean[d], std[d], conv_w[NF,KS], conv_b[NF], fc_w[NF,C], fc_b[C]
    magic = 0x434E4E31  # "CNN1"
    out = struct.pack("<5i", magic, d, C, NUM_FILTERS, KERNEL_SIZE)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], NF = hd[3], KS = hd[4];
    if (d != 64 || C != 2 || NF != 8 || KS != 3) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + (long)d * 4 * 2 + (long)NF * KS * 4 + (long)NF * 4 + (long)NF * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *conv_w = ptr; ptr += NF * KS;
    float *conv_b = ptr; ptr += NF;
    float *fc_w = ptr; ptr += NF * C;
    float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float x_norm[64];
    float conv_out[64][8];
    float gap[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int f = 0; f < NF; f++) {
            const float *w = conv_w + f * KS;
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                if (j - 1 >= 0) sum += x_norm[j - 1] * w[0];
                sum += x_norm[j] * w[1];
                if (j + 1 < d) sum += x_norm[j + 1] * w[2];
                conv_out[j][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        for (int f = 0; f < NF; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[j][f];
            gap[f] = sum / d;
        }

        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < NF; f++) {
                sum += gap[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```