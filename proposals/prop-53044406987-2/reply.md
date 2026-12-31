```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 5, global max-pool, 2-class dense) on per-position z-scored bytes.
Why: Anomalies are local (spikes ±8σ, level shifts +6σ) or spectral (frequency change). Small kernels act as learned derivative/band-pass filters; max-pooling picks the strongest anomaly response anywhere in the 64-sample window. This captures temporal structure that position-wise linear models miss.
Failure signal: Dev accuracy does not exceed label-linear by ≥1% (absolute).
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
N_FILTERS = 8
KERNEL = 5
PADDING = 2  # (KERNEL-1)//2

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

    # Per-position normalization on full training set
    X_float = X_bytes.astype(np.float32)
    mean = X_float.mean(axis=0)
    std = X_float.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_float - mean) / std  # (n, 64)

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    W_conv = rng.normal(0, math.sqrt(2.0 / (KERNEL * 1)), (KERNEL, N_FILTERS)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    W_dense = rng.normal(0, math.sqrt(2.0 / N_FILTERS), (N_FILTERS, 2)).astype(np.float32)
    b_dense = np.zeros(2, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]
            yy = y[idx]
            bsz = len(yy)

            # Forward
            x_pad = np.pad(x, ((0,0),(PADDING,PADDING)), mode='constant')  # (b, 68)
            windows = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL, axis=1)  # (b, 64, 5)
            conv_out = windows @ W_conv + b_conv  # (b, 64, 8)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)  # (b, 8)
            logits = pool_out @ W_dense + b_dense  # (b, 2)

            # Softmax + CE gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(bsz), yy] -= 1.0
            grad_logits /= bsz

            # Dense backward
            grad_W_dense = pool_out.T @ grad_logits
            grad_b_dense = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_dense.T

            # Max-pool backward
            max_pos = relu_out.argmax(axis=1)
            grad_relu = np.zeros_like(relu_out)
            for i in range(bsz):
                for c in range(N_FILTERS):
                    grad_relu[i, max_pos[i,c], c] = grad_pool[i,c]

            # ReLU backward
            grad_conv = grad_relu * (conv_out > 0)

            # Conv backward
            grad_W_conv = np.sum(np.matmul(windows.transpose(0,2,1), grad_conv), axis=0)
            grad_b_conv = grad_conv.sum(axis=(0,1))
            grad_windows = grad_conv @ W_conv.T  # (b, 64, 5)
            grad_x_pad = np.zeros_like(x_pad)
            for i in range(64):
                grad_x_pad[:, i:i+KERNEL] += grad_windows[:, i, :]
            # grad_x not needed further

            # L2
            grad_W_conv += L2 * W_conv
            grad_W_dense += L2 * W_dense

            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1-beta1) * gr
                v[i] = beta2 * v[i] + (1-beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save: magic, d, n_filters, kernel, classes; then mean, std, W_conv, b_conv, W_dense, b_dense
    magic = 0x314E4E43  # 'CNN1' little-endian
    out = struct.pack("<5i", magic, d, N_FILTERS, KERNEL, 2)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_filters = hd[2], kernel = hd[3], classes = hd[4];
    if (d != 64 || n_filters != 8 || kernel != 5 || classes != 2) {
        fprintf(stderr, "unexpected architecture params\n"); return 3;
    }
    long expected = 20L + (long)d * 2 * 4 + (long)kernel * n_filters * 4 + (long)n_filters * 4
                    + (long)n_filters * classes * 4 + (long)classes * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)kernel * n_filters;
    const float *W_dense = b_conv + n_filters;
    const float *b_dense = W_dense + (long)n_filters * classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xnorm[64];
    float max_val[8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int f = 0; f < n_filters; f++) max_val[f] = -INFINITY;

        for (int p = 0; p < d; p++) {
            float acc[8];
            for (int f = 0; f < n_filters; f++) acc[f] = b_conv[f];
            for (int kk = 0; kk < kernel; kk++) {
                int idx = p + kk - 2;
                if (idx >= 0 && idx < d) {
                    float xv = xnorm[idx];
                    for (int f = 0; f < n_filters; f++) {
                        acc[f] += xv * W_conv[(long)kk * n_filters + f];
                    }
                }
            }
            for (int f = 0; f < n_filters; f++) {
                if (acc[f] > max_val[f]) max_val[f] = acc[f];
            }
        }

        float logits[2] = {b_dense[0], b_dense[1]};
        for (int f = 0; f < n_filters; f++) {
            logits[0] += max_val[f] * W_dense[(long)f * 2 + 0];
            logits[1] += max_val[f] * W_dense[(long)f * 2 + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```