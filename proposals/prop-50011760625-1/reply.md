```hypothesis
Family: label-cnn1d (1D CNN with 8 filters, kernel 5, global average pooling).
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns that convolutions capture better than linear models. The tiny CNN adds only ~200 params and ~2k FLOPs/item.
Failure: If dev accuracy <= label-linear, the overhead isn't justified.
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
KERNEL_SIZE = 5
PADDING = KERNEL_SIZE // 2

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
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std

    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(Xb):
        b = Xb.shape[0]
        Xb_pad = np.pad(Xb, ((0,0), (PADDING, PADDING)), mode='constant')
        windows = np.lib.stride_tricks.sliding_window_view(Xb_pad, KERNEL_SIZE, axis=1)
        conv_out = windows @ conv_w.T + conv_b
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.mean(axis=1)
        logits = pool_out @ fc_w + fc_b
        return logits, pool_out, relu_out, windows

    def softmax_cross_entropy_grad(logits, yb):
        b = logits.shape[0]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(b), yb] -= 1.0
        return probs / b

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_norm[idx]
            yb = y[idx]

            logits, pool_out, relu_out, windows = forward_batch(Xb)
            g_logits = softmax_cross_entropy_grad(logits, yb)

            g_fc_w = pool_out.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)

            g_pool = g_logits @ fc_w.T
            g_relu = g_pool[:, np.newaxis, :] / 64.0 * (relu_out > 0)

            g_relu_flat = g_relu.reshape(-1, NUM_FILTERS)
            windows_flat = windows.reshape(-1, KERNEL_SIZE)
            g_conv_w = g_relu_flat.T @ windows_flat + L2 * conv_w
            g_conv_b = g_relu_flat.sum(axis=0)

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E4E31
    header = struct.pack("<5I", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    out = header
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1];
    int num_filters = hd[2];
    int kernel_size = hd[3];
    int C = hd[4];
    if (d != 64 || num_filters != 8 || kernel_size != 5 || C != 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + (long)(d + d + num_filters*kernel_size + num_filters + num_filters*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(wb + 20);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *conv_w = ptr; ptr += num_filters * kernel_size;
    float *conv_b = ptr; ptr += num_filters;
    float *fc_w = ptr; ptr += num_filters * C;
    float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float x_norm[64];
    float pad[68];
    float relu_acc[8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mean[j]) / std[j];
        pad[0] = pad[1] = 0.0f;
        memcpy(pad + 2, x_norm, d * sizeof(float));
        pad[66] = pad[67] = 0.0f;
        for (int f = 0; f < num_filters; f++) relu_acc[f] = 0.0f;

        for (int p = 0; p < d; p++) {
            for (int f = 0; f < num_filters; f++) {
                float sum = conv_b[f];
                const float *w = conv_w + f * kernel_size;
                for (int kk = 0; kk < kernel_size; kk++) sum += pad[p + kk] * w[kk];
                if (sum > 0.0f) relu_acc[f] += sum;
            }
        }

        float pool[8];
        for (int f = 0; f < num_filters; f++) pool[f] = relu_acc[f] / d;

        float logits[2];
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < num_filters; f++) sum += pool[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```