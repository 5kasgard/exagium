```hypothesis
Family: label-conv1d. A 1D convolution (8 filters, kernel 5) with ReLU, global max pooling, and a linear head. Weight sharing across time gives translation invariance for local anomalies (spikes, level shifts, frequency changes) that label-linear must learn per position. Expect dev accuracy > label-linear by ≥0.5%; if not, the hypothesis fails.
```
```python
"""label-conv1d: 1D conv + max pooling + linear for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic, d, kernel_size, num_filters, num_classes, mean[d], std[d],
conv_w[kernel_size*num_filters], conv_b[num_filters],
fc_w[num_filters*num_classes], fc_b[num_classes] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
KERNEL_SIZE = 5
NUM_FILTERS = 8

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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2 and card["input"]["bytes"] == 64

    rng = np.random.default_rng(SEED)

    # Normalization per byte position (fixed, not learned)
    X_f64 = X.astype(np.float64)
    mean = X_f64.mean(axis=0)
    std = X_f64.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_f64 - mean) / std  # (n, d)

    # Create padded patches for same convolution: pad 2 on each side
    pad = KERNEL_SIZE // 2
    X_pad = np.pad(X_norm, ((0,0), (pad, pad)), mode='constant', constant_values=0.0)  # (n, d+2*pad)
    # Strided view to get patches (n, d, kernel_size)
    from numpy.lib.stride_tricks import sliding_window_view
    patches = sliding_window_view(X_pad, KERNEL_SIZE, axis=1)  # (n, d, kernel_size)

    # Parameters
    F = NUM_FILTERS
    # Glorot uniform initialization
    limit_conv = math.sqrt(6.0 / (KERNEL_SIZE + F))
    W_conv = rng.uniform(-limit_conv, limit_conv, (KERNEL_SIZE, F)).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    limit_fc = math.sqrt(6.0 / (F + C))
    W_fc = rng.uniform(-limit_fc, limit_fc, (F, C)).astype(np.float32)
    b_fc = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X_norm.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    indices = np.arange(n)

    for epoch in range(max_epochs):
        rng.shuffle(indices)
        for start in range(0, n, BATCH):
            idx = indices[start:start+BATCH]
            batch_patches = patches[idx]          # (b, d, K)
            batch_y = y[idx]                      # (b,)
            bsize = len(idx)

            # Forward
            # conv: (b, d, K) @ (K, F) -> (b, d, F)
            conv_out = np.einsum('bdk,kf->bdf', batch_patches, W_conv) + b_conv  # (b, d, F)
            relu_out = np.maximum(conv_out, 0.0)
            # max pooling over d
            pool_out = relu_out.max(axis=1)       # (b, F)
            # record argmax for backward
            argmax = relu_out.argmax(axis=1)      # (b, F)
            logits = pool_out @ W_fc + b_fc       # (b, C)
            # Softmax cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Loss
            correct_logprobs = -np.log(probs[np.arange(bsize), batch_y] + 1e-12)
            data_loss = correct_logprobs.mean()
            reg_loss = 0.5 * L2 * (np.sum(W_conv**2) + np.sum(W_fc**2))
            loss = data_loss + reg_loss

            # Backward
            dlogits = probs.copy()
            dlogits[np.arange(bsize), batch_y] -= 1.0
            dlogits /= bsize

            # fc
            dW_fc = pool_out.T @ dlogits + L2 * W_fc
            db_fc = dlogits.sum(axis=0)
            dpool = dlogits @ W_fc.T  # (b, F)

            # max pooling backward
            drelu = np.zeros_like(relu_out)
            for i in range(bsize):
                for f in range(F):
                    drelu[i, argmax[i, f], f] = dpool[i, f]

            # ReLU backward
            dconv = drelu * (conv_out > 0)

            # conv backward
            # dW_conv = patches^T @ dconv  (K, F)
            # reshape patches to (b*d, K), dconv to (b*d, F)
            patches_flat = batch_patches.reshape(-1, KERNEL_SIZE)
            dconv_flat = dconv.reshape(-1, F)
            dW_conv = patches_flat.T @ dconv_flat + L2 * W_conv
            db_conv = dconv_flat.sum(axis=0)

            grads = [dW_conv.astype(np.float32), db_conv.astype(np.float32),
                     dW_fc.astype(np.float32), db_fc.astype(np.float32)]

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434E4E31  # 'CNN1' little-endian
    header = struct.pack("<5i", magic, d, KERNEL_SIZE, NUM_FILTERS, C)
    # mean, std, conv_w, conv_b, fc_w, fc_b all float32 little-endian
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D conv (kernel 5, 8 filters) + ReLU + global max pooling + linear (2 classes).
 * Weights format: magic(0x434E4E31), d, K, F, C; float32 mean[d], std[d],
 * conv_w[K*F], conv_b[F], fc_w[F*C], fc_b[C]. All little-endian. */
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
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 8 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (d + d + K*F + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + K * F;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64];
    float conv_out[64][8];
    float pool_max[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            in_f[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution with same padding (pad 2 zeros each side)
        for (int f = 0; f < F; f++) {
            pool_max[f] = -1e30f;
            for (int p = 0; p < d; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - 2;  // K=5, pad=2
                    float val = (idx >= 0 && idx < d) ? in_f[idx] : 0.0f;
                    sum += val * conv_w[kk * F + f];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > pool_max[f]) pool_max[f] = relu;
            }
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < F; f++) {
                s += pool_max[f] * fc_w[f * C + c];
            }
            scores[c] = s;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```