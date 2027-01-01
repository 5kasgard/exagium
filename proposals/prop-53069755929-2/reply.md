```hypothesis
Family: label-conv1d. A 1D CNN with 16 filters of kernel size 5, ReLU, global max pooling, and a linear head. The sinusoidal signal with anomalies (spikes, level shifts, frequency changes) exhibits local temporal patterns that convolutional filters can detect efficiently. If dev accuracy does not exceed label-linear, it suggests anomalies are not locally distinguishable or the linear per-position model already captures the discriminative information.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
K = 16          # number of filters
L = 5           # kernel size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8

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
    C = card["classes"]
    d = X_bytes.shape[1]  # should be 64
    assert d == 64
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Compute per-position mean and std
    X_float = X_bytes.astype(np.float32)
    mean = X_float.mean(axis=0)
    std = X_float.std(axis=0)
    std[std < 1e-8] = 1.0
    X_norm = (X_float - mean) / std  # (n, d)

    # Initialize parameters
    # conv_W: (K, L)
    conv_W = (rng.uniform(-1, 1, (K, L)) * math.sqrt(6.0 / (L + K))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    # lin_W: (K, C)
    lin_W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / (K + C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, lin_W, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    from numpy.lib.stride_tricks import sliding_window_view

    T = d - L + 1  # 60

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X_norm[idx]  # (B, d)
            y_batch = y[idx]
            B = X_batch.shape[0]

            # Forward
            windows = sliding_window_view(X_batch, L, axis=1)  # (B, T, L)
            conv_out = np.einsum('btl,kl->btk', windows, conv_W) + conv_b  # (B, T, K)
            relu_out = np.maximum(conv_out, 0)
            # Global max pooling
            max_vals = np.max(relu_out, axis=1)  # (B, K)
            max_indices = np.argmax(relu_out, axis=1)  # (B, K) - for backward
            logits = max_vals @ lin_W + lin_b  # (B, C)
            # Softmax
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            # Loss gradient
            dlogits = probs.copy()
            dlogits[np.arange(B), y_batch] -= 1.0
            dlogits /= B

            # Backward linear
            dlin_W = max_vals.T @ dlogits  # (K, C)
            dlin_b = np.sum(dlogits, axis=0)  # (C,)
            dmax_vals = dlogits @ lin_W.T  # (B, K)

            # Backward max pooling + ReLU
            drelu_out = np.zeros_like(relu_out)
            batch_idx = np.arange(B)[:, None]
            filter_idx = np.arange(K)[None, :]
            drelu_out[batch_idx, max_indices, filter_idx] = dmax_vals
            drelu_out *= (conv_out > 0)

            # Backward convolution
            dconv_W = np.einsum('btl,btk->kl', windows, drelu_out)  # (K, L)
            dconv_b = np.sum(drelu_out, axis=(0,1))  # (K,)

            # Add L2 regularization gradients
            dconv_W += L2 * conv_W
            dlin_W += L2 * lin_W

            grads = [dconv_W, dconv_b, dlin_W, dlin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Save weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, K, L, C)
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    body += conv_W.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    body += lin_W.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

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
    unsigned char *wdata = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wdata;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || K != 16 || L != 5 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int T = d - L + 1; // 60
    long expected = 20 + 4L * (2L*d + (long)K*L + K + (long)K*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)K * L;
    const float *lin_W = conv_b + K;
    const float *lin_b = lin_W + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *max_vals = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int f = 0; f < K; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < T; t++) {
                float sum = conv_b[f];
                for (int l = 0; l < L; l++) {
                    float val = (xi[t + l] - mean[t + l]) / std[t + l];
                    sum += val * conv_W[(long)f * L + l];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > max_val) max_val = relu;
            }
            max_vals[f] = max_val;
        }
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < K; f++) {
                sum += max_vals[f] * lin_W[(long)f * C + c];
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