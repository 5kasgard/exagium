```hypothesis
Family: label-cnn1d (1D convolutional network with global max-pooling).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small 1D CNN can detect better than a linear model. The CNN learns local filters, ReLU activations, and max-pooling over time, providing translation-invariant feature extraction. With 16 filters of length 5, the model has ~260 parameters, keeping inference fast.
Failure signal: If dev accuracy does not exceed label-linear (or majority baseline), the anomalies are not locally distinguishable or the model capacity is insufficient.
```

```python
"""1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score normalization -> Conv1D(K=16, L=5, ReLU) -> GlobalMaxPool -> Linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=30."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
K = 16          # number of filters
L = 5           # filter length
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Normalization (per position)
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std

    # Initialize parameters
    # Conv weight: (K, L), He init for ReLU
    conv_w = (rng.normal(0, math.sqrt(2.0 / L), (K, L))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    # Linear weight: (K, C), Xavier
    lin_w = (rng.normal(0, math.sqrt(2.0 / (K + C)), (K, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute patch indices for convolution
    patch_len = d - L + 1  # 60
    # We'll use stride_tricks for efficient patch extraction
    from numpy.lib.stride_tricks import sliding_window_view

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx]          # (B, 64)
            yb = y[idx]           # (B,)
            B = xb.shape[0]

            # Forward
            patches = sliding_window_view(xb, L, axis=1)   # (B, 60, 5)
            conv_out = np.einsum('bij,kj->bik', patches, conv_w) + conv_b   # (B, 60, K)
            relu_out = np.maximum(conv_out, 0)
            max_pool = np.max(relu_out, axis=1)           # (B, K)
            max_idx = np.argmax(relu_out, axis=1)         # (B, K)
            logits = max_pool @ lin_w + lin_b               # (B, C)

            # Softmax cross-entropy
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            loss = -np.mean(np.log(probs[np.arange(B), yb] + 1e-12))

            # Backward
            d_logits = probs
            d_logits[np.arange(B), yb] -= 1
            d_logits /= B

            # Linear gradients
            d_lin_w = max_pool.T @ d_logits + L2 * lin_w
            d_lin_b = np.sum(d_logits, axis=0)
            d_max_pool = d_logits @ lin_w.T                # (B, K)

            # MaxPool gradients (scatter)
            d_relu = np.zeros_like(relu_out)
            d_relu[np.arange(B)[:, None], max_idx, np.arange(K)] = d_max_pool

            # ReLU gradients
            d_conv = d_relu * (conv_out > 0)

            # Conv gradients
            d_conv_b = np.sum(d_conv, axis=(0, 1)) + L2 * conv_b
            d_conv_w = np.einsum('bik,bij->kj', d_conv, patches) + L2 * conv_w

            grads = [d_conv_w, d_conv_b, d_lin_w, d_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, K, L, C, mean[d], std[d], conv_w[K][L], conv_b[K], lin_w[K][C], lin_b[C]
    magic = 0x434E4E31  # "1NNC"
    out = struct.pack("<5i", magic, d, K, L, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for anomaly detection: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // Expected weight size: 20 + 4*(d + d + K*L + K + K*C + C)
    long expected = 20 + 4L * (d + d + (long)K * L + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 20);
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *conv_w = ptr; ptr += (long)K * L;
    float *conv_b = ptr; ptr += K;
    float *lin_w  = ptr; ptr += (long)K * C;
    float *lin_b  = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * (d - L + 1) * K);
    float *max_pool = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU
        int patch_len = d - L + 1;
        for (int f = 0; f < K; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < patch_len; t++) {
                float sum = conv_b[f];
                for (int l = 0; l < L; l++) {
                    sum += norm[t + l] * conv_w[f * L + l];
                }
                float relu = sum > 0 ? sum : 0;
                if (relu > max_val) max_val = relu;
            }
            max_pool[f] = max_val;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < K; f++) {
                sum += max_pool[f] * lin_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(norm); free(conv_out); free(max_pool); free(logits);
    free(wb); if (x) free(x);
    return 0;
}
```