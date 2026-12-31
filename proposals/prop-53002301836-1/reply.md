```hypothesis
Family: label-conv1d – a 1D convolutional layer (filter size 5, 8 filters) with ReLU, global max pooling, and a linear output.  
Why: Anomalies are local patterns (spikes, level shifts, frequency changes) in a noisy sinusoid with random phase; weight sharing captures these irrespective of position, while label-linear's per-position tables cannot.  
Failure signal: Dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, chosen on tuning split last 20% of train.in)
FILTER_SIZE = 5
NUM_FILTERS = 8
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000  # max samples seen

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
    d = card["input"]["bytes"]  # 64
    assert d == 64

    # Normalize to [-1, 1] (float32)
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5  # shape (N, 64)

    N = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    # conv_W: (NUM_FILTERS, FILTER_SIZE)
    # conv_b: (NUM_FILTERS,)
    # lin_W: (NUM_FILTERS, C)
    # lin_b: (C,)
    scale = math.sqrt(6.0 / FILTER_SIZE)
    conv_W = (rng.uniform(-1, 1, (NUM_FILTERS, FILTER_SIZE)) * scale).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    scale2 = math.sqrt(6.0 / NUM_FILTERS)
    lin_W = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * scale2).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, lin_W, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute sliding windows for convolution: (N, 60, FILTER_SIZE)
    from numpy.lib.stride_tricks import sliding_window_view
    X_win = sliding_window_view(X, FILTER_SIZE, axis=1)  # (N, 60, 5)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for epoch in range(max_epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x_win = X_win[idx]          # (B, 60, 5)
            yy = y[idx]                 # (B,)

            # Forward
            # conv: (B, 60, 5) @ (5, F) -> (B, 60, F) + b
            conv_out = np.einsum('bti,fi->btf', x_win, conv_W) + conv_b  # (B, 60, F)
            relu_out = np.maximum(conv_out, 0)
            # global max pooling over time: (B, F)
            pool_out = np.max(relu_out, axis=1)
            # linear: (B, F) @ (F, C) + b -> (B, C)
            logits = pool_out @ lin_W + lin_b

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # (B, C)

            # Backward linear
            grad_lin_W = pool_out.T @ grad_logits + L2 * lin_W   # (F, C)
            grad_lin_b = grad_logits.sum(axis=0)                 # (C,)
            grad_pool = grad_logits @ lin_W.T                    # (B, F)

            # Backward max pooling: route gradient to max positions
            # Find max positions (first max) for each batch and filter
            max_pos = np.argmax(relu_out, axis=1)  # (B, F)
            grad_relu = np.zeros_like(relu_out)
            for b in range(len(yy)):
                for f in range(NUM_FILTERS):
                    grad_relu[b, max_pos[b, f], f] = grad_pool[b, f]

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward convolution
            # grad_conv_W: sum over batch and time of x_win[b,t,:] * grad_conv[b,t,f]
            # Using einsum: (B, T, 5) and (B, T, F) -> (5, F)
            grad_conv_W = np.einsum('bti,btf->fi', x_win, grad_conv) + L2 * conv_W
            grad_conv_b = grad_conv.sum(axis=(0,1))  # (F,)

            grads = [grad_conv_W, grad_conv_b, grad_lin_W, grad_lin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, FILTER_SIZE, NUM_FILTERS, C
    magic = 0x434E5631  # "CNV1"
    header = struct.pack("<5i", magic, d, FILTER_SIZE, NUM_FILTERS, C)
    # All arrays in float32 little-endian
    body = (conv_W.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_W.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    if (hd[0] != 0x434E5631) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_W = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *lin_W = p; p += F * C;
    const float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc(60 * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1]
        float in_f[64];
        for (int j = 0; j < 64; j++) in_f[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f * K;
            float b = conv_b[f];
            for (int t = 0; t < 60; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += in_f[t + kk] * w[kk];
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling over time
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f]; // t=0
            for (int t = 1; t < 60; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * lin_W[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pool_out); free(logits);
    if (x) free(x); free(wb);
    return 0;
}
```