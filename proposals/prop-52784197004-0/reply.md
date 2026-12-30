```hypothesis
Family: cnn1d (1D convolution + global max pooling + linear). Anomalies are local temporal patterns (spikes, level shifts, frequency changes) in 64-sample sinusoids. A small CNN with 16 filters of kernel size 5 can detect these motifs better than per-position linear models. If dev accuracy does not exceed label-linear by at least 0.5% (i.e., ≤0.9745), the extra compute is not justified.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 123
NUM_FILTERS = 16
KERNEL_SIZE = 5
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = ((Xf - mean) / std).astype(np.float32)

    fan_in = KERNEL_SIZE
    conv_w = rng.normal(0, np.sqrt(2.0 / fan_in), size=(NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    fan_in_dense = NUM_FILTERS
    dense_w = rng.normal(0, np.sqrt(2.0 / fan_in_dense), size=(NUM_FILTERS, C)).astype(np.float32)
    dense_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    out_len = d - KERNEL_SIZE + 1

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = Xn[idx]
            yy = y[idx]
            B = x.shape[0]

            patches = np.lib.stride_tricks.sliding_window_view(x, KERNEL_SIZE, axis=1)
            conv_out = patches @ conv_w.T + conv_b
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)
            pool_argmax = relu_out.argmax(axis=1)

            logits = pool_out @ dense_w + dense_b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B

            grad_dense_w = pool_out.T @ grad_logits + L2 * dense_w
            grad_dense_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ dense_w.T

            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(NUM_FILTERS):
                    pos = pool_argmax[b, f]
                    grad_relu[b, pos, f] = grad_pool[b, f]

            grad_conv = grad_relu * (conv_out > 0)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                g = grad_conv[:, :, f]
                grad_conv_b[f] = g.sum()
                for k in range(KERNEL_SIZE):
                    grad_conv_w[f, k] = (g * patches[:, :, k]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, KERNEL_SIZE, NUM_FILTERS, C)
    mean_f32 = mean.astype(np.float32)
    std_f32 = std.astype(np.float32)
    out = header
    out += mean_f32.tobytes()
    out += std_f32.tobytes()
    out += conv_w.astype(np.float32).tobytes()
    out += conv_b.astype(np.float32).tobytes()
    out += dense_w.astype(np.float32).tobytes()
    out += dense_b.astype(np.float32).tobytes()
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1];
    int kernel_size = hd[2];
    int num_filters = hd[3];
    int C = hd[4];
    int out_len = d - kernel_size + 1;
    long expected = 20 + (long)d * 4 * 2 + (long)num_filters * kernel_size * 4 + (long)num_filters * 4 + (long)num_filters * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)num_filters * kernel_size;
    const float *dense_w = conv_b + num_filters;
    const float *dense_b = dense_w + (long)num_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *conv_out = malloc(out_len * num_filters * sizeof(float));
    float *pool_out = malloc(num_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            in_f[j] = (xi[j] - mean[j]) / std[j];
        }
        for (int f = 0; f < num_filters; f++) {
            const float *w = conv_w + f * kernel_size;
            float b = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float sum = b;
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += in_f[t + kk] * w[kk];
                }
                conv_out[t * num_filters + f] = sum > 0.0f ? sum : 0.0f;
            }
        }
        for (int f = 0; f < num_filters; f++) {
            float maxv = conv_out[f];
            for (int t = 1; t < out_len; t++) {
                float v = conv_out[t * num_filters + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pool_out[f] * dense_w[f * C + c];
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