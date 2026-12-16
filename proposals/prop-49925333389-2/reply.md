```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear).
Why: Anomalies (spike, level shift, frequency change) are temporal patterns. A small 1D CNN with kernel size 5 learns local feature detectors (edges, frequency shifts) and global max pooling gives translation invariance, which the per-byte linear model lacks. This should raise dev accuracy while keeping inference very fast (≈5k FLOPs/item).
Failure sign: Dev accuracy ≤ label-linear or inference cost > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN (16 filters, kernel 5) + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 80
N_FILTERS = 16
KERNEL_SIZE = 5
NORMALIZE = 127.5  # (byte - 127.5) / 127.5 -> [-1, 1]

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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Normalize to [-1, 1]
    X = (X.astype(np.float32) - NORMALIZE) / NORMALIZE

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    # conv_w: (kernel_size, n_filters)
    fan_in, fan_out = KERNEL_SIZE, N_FILTERS
    scale = math.sqrt(6.0 / (fan_in + fan_out))
    conv_w = rng.uniform(-scale, scale, (KERNEL_SIZE, N_FILTERS)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    # fc_w: (n_filters, C)
    fan_in, fan_out = N_FILTERS, C
    scale = math.sqrt(6.0 / (fan_in + fan_out))
    fc_w = rng.uniform(-scale, scale, (N_FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute im2col indices for speed
    # For each batch we'll use sliding_window_view
    from numpy.lib.stride_tricks import sliding_window_view

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]                     # (B, 64)
            yy = y[idx]                    # (B,)
            B = x.shape[0]

            # Forward
            x_col = sliding_window_view(x, KERNEL_SIZE, axis=1)  # (B, 60, 5)
            conv_out = np.matmul(x_col, conv_w) + conv_b         # (B, 60, 16)
            relu_out = np.maximum(conv_out, 0)
            # Global max pool: keep argmax for backward
            max_idx = relu_out.argmax(axis=1)                    # (B, 16)
            pool_out = relu_out[np.arange(B)[:, None], max_idx, np.arange(N_FILTERS)]  # (B, 16)
            logits = np.matmul(pool_out, fc_w) + fc_b            # (B, 2)
            # Softmax + cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Loss (not used for grad, but could monitor)
            # Backward
            dlogits = probs
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B

            dfc_w = np.matmul(pool_out.T, dlogits) + 2 * L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpool = np.matmul(dlogits, fc_w.T)                   # (B, 16)

            # Backprop through max pool (gradient to max positions only)
            drelu = np.zeros_like(relu_out)
            drelu[np.arange(B)[:, None], max_idx, np.arange(N_FILTERS)] = dpool
            # Backprop through ReLU
            dconv = drelu * (conv_out > 0)
            # Backprop through conv
            dconv_w = np.einsum('bpi,bpf->pi', x_col, dconv) + 2 * L2 * conv_w
            dconv_b = dconv.sum(axis=(0, 1))

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    # Magic: 0x434E4E31 ('CNN1' little-endian)
    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, N_FILTERS, KERNEL_SIZE, C)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D conv (16 filters, kernel 5) + global max pool + linear (2 classes).
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_filters = hd[2], kernel = hd[3], C = hd[4];
    if (d != 64 || n_filters != 16 || kernel != 5 || C != 2) {
        fprintf(stderr, "unexpected dims: d=%d nf=%d k=%d C=%d\n", d, n_filters, kernel, C); return 3;
    }
    long expected = 20 + 4L * (kernel * n_filters + n_filters + n_filters * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + kernel * n_filters;
    const float *fc_w = conv_b + n_filters;
    const float *fc_b = fc_w + n_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64];
    float conv_out[60][16];
    float max_val[16];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1, 1]
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution + ReLU
        for (int f = 0; f < n_filters; f++) max_val[f] = -INFINITY;
        for (int p = 0; p <= d - kernel; p++) {
            for (int f = 0; f < n_filters; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel; kk++) {
                    sum += in_f[p + kk] * conv_w[kk * n_filters + f];
                }
                if (sum < 0) sum = 0;
                if (sum > max_val[f]) max_val[f] = sum;
            }
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < n_filters; f++) sum += max_val[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```