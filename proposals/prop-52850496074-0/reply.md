```hypothesis
Family: label-cnn1d (1D CNN with global pooling). The 64-byte windows are temporal signals; a small 1D convolution (8 filters, kernel 5) captures local anomaly patterns (spikes, frequency shifts) that linear models miss. Global average pooling yields translation invariance and a tiny 8-d representation for the final linear layer. Expect >0.98 accuracy at ~10k instructions/item. Failure: if accuracy <= label-linear (0.9695) or inference exceeds 20k instructions.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
N_FILTERS = 8
KERNEL_SIZE = 5
PADDING = 2  # (KERNEL_SIZE - 1) // 2

rng = np.random.default_rng(SEED)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position z-score normalization (matches ordinal encoding in card)
    means = np.zeros(d, dtype=np.float32)
    inv_stds = np.zeros(d, dtype=np.float32)
    X = np.zeros((n, d), dtype=np.float32)
    for j in range(d):
        v = X_bytes[:, j].astype(np.float64)
        mu = v.mean()
        sd = v.std()
        if sd == 0:
            sd = 1.0
        means[j] = mu
        inv_stds[j] = 1.0 / sd
        X[:, j] = (v - mu) * inv_stds[j]

    # Reshape for conv1d: (N, 1, 64)
    X = X.reshape(n, 1, d)

    # Initialize weights
    # Conv: (out_channels, in_channels, kernel_size) = (8, 1, 5)
    fan_in = 1 * KERNEL_SIZE
    conv_w = (rng.uniform(-1, 1, (N_FILTERS, 1, KERNEL_SIZE)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, dtype=np.float32)

    # Linear: (N_FILTERS, C) = (8, 2)
    fan_in_lin = N_FILTERS
    lin_w = (rng.uniform(-1, 1, (N_FILTERS, C)) * math.sqrt(6.0 / fan_in_lin)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute output length after conv with padding (should equal d)
    out_len = d

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, 1, 64)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # Forward conv: im2col for vectorization
            # x_padded: (B, 1, 64 + 2*PADDING)
            x_pad = np.pad(x, ((0, 0), (0, 0), (PADDING, PADDING)), mode='constant')
            # windows: (B, out_len, KERNEL_SIZE)
            windows = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL_SIZE, axis=2).squeeze(1)  # (B, 64, 5)
            # conv_out: (B, N_FILTERS, out_len)
            conv_out = np.einsum('bpk,fk->bfp', windows, conv_w.squeeze(1)) + conv_b[:, None]  # (B, 8, 64)
            # ReLU
            h = np.maximum(conv_out, 0)

            # Global average pooling: (B, N_FILTERS)
            pool = h.mean(axis=2)

            # Linear
            logits = pool @ lin_w + lin_b  # (B, 2)

            # Softmax + cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, 2)

            # Backprop linear
            grad_lin_w = pool.T @ grad_logits + L2 * lin_w  # (8, 2)
            grad_lin_b = grad_logits.sum(axis=0)            # (2,)

            # Backprop pool -> h
            grad_pool = grad_logits @ lin_w.T               # (B, 8)
            grad_h = grad_pool[:, :, None] / out_len        # (B, 8, 64)

            # Backprop ReLU
            grad_h[h == 0] = 0

            # Backprop conv
            # grad_conv_w: (8, 5)
            grad_conv_w = np.einsum('bfp,bpk->fk', grad_h, windows) + L2 * conv_w.squeeze(1)
            grad_conv_b = grad_h.sum(axis=(0, 2))           # (8,)

            grads = [grad_conv_w[:, None, :], grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Format: magic, d, C, N_FILTERS, KERNEL_SIZE, PADDING
    # then means[d], inv_stds[d], conv_w[N_FILTERS][KERNEL_SIZE], conv_b[N_FILTERS], lin_w[N_FILTERS][C], lin_b[C]
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, C, N_FILTERS, KERNEL_SIZE, PADDING)
    body = (
        means.astype("<f4").tobytes() +
        inv_stds.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +   # (8,1,5) -> 40 floats
        conv_b.astype("<f4").tobytes() +   # 8
        lin_w.astype("<f4").tobytes() +    # (8,2) -> 16
        lin_b.astype("<f4").tobytes()      # 2
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* 1D CNN inference for anomaly detection: ./infer weights.bin in.rec N */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4], P = hd[5];
    if (d != 64 || C != 2 || F != 8 || K != 5 || P != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected weight size: header(24) + means[64]*4 + inv_stds[64]*4 + conv_w[8*5]*4 + conv_b[8]*4 + lin_w[8*2]*4 + lin_b[2]*4
    long expected = 24 + (64+64+40+8+16+2)*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *p = (float *)(wb + 24);
    float *means = p; p += 64;
    float *inv_stds = p; p += 64;
    float *conv_w = p; p += 40;   // [F][K] = [8][5]
    float *conv_b = p; p += 8;
    float *lin_w = p; p += 16;    // [F][C] = [8][2]
    float *lin_b = p;             // [2]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float x_norm[64];
    float h[8][64];
    float pool[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - means[j]) * inv_stds[j];
        }

        // Conv1d with padding=2, kernel=5, stride=1
        for (int f = 0; f < F; f++) {
            float bias = conv_b[f];
            const float *w = conv_w + f * K;
            for (int t = 0; t < d; t++) {
                float acc = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - P + kk;  // t - 2 + kk
                    if (idx >= 0 && idx < d) {
                        acc += x_norm[idx] * w[kk];
                    }
                }
                h[f][t] = acc > 0.0f ? acc : 0.0f;  // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += h[f][t];
            pool[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < F; f++) {
                acc += pool[f] * lin_w[f * C + c];
            }
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```