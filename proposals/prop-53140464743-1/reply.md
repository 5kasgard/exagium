```hypothesis
Family: anocnn1 (small 1D CNN for anomaly detection).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that 1D convolutions with kernel size 3 can capture. Global max pooling provides translation invariance. The model has only ~8*3 + 8 + 8*2 + 2 = 62 parameters, so it trains fast and infers with ~500 multiply-adds per item.
Failure: If dev accuracy <= 0.9880 or instructions per item > 50000, the model does not improve on the best known.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
NUM_FILTERS = 8
KERNEL_SIZE = 3

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):  # x: uint8 [0,255] -> float32 [-1,1]
    return (x.astype(np.float32) - 127.5) / 127.5

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    X = normalize(X_bytes)

    rng = np.random.default_rng(SEED)

    # Initialize weights
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute patch indices for convolution
    out_len = d - KERNEL_SIZE + 1  # 62
    patch_idx = np.lib.stride_tricks.sliding_window_view(np.arange(d), KERNEL_SIZE)  # (62, 3)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]  # (B, 64)
            yy = y[idx]
            B = len(idx)

            # Forward
            # im2col: (B, 62, 3)
            patches = x[:, patch_idx]  # (B, 62, 3)
            patches_flat = patches.reshape(-1, KERNEL_SIZE)  # (B*62, 3)
            conv_out_flat = patches_flat @ W_conv.T + b_conv  # (B*62, F)
            conv_out = conv_out_flat.reshape(B, out_len, NUM_FILTERS)  # (B, 62, F)
            relu_out = np.maximum(conv_out, 0)
            # Global max pooling
            pooled = relu_out.max(axis=1)  # (B, F)
            logits = pooled @ W_fc + b_fc  # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # Backward FC
            grad_W_fc = pooled.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_fc.T  # (B, F)

            # Backward pooling (max)
            grad_relu = np.zeros_like(relu_out)
            max_indices = relu_out.argmax(axis=1)  # (B, F)
            for b in range(B):
                for f in range(NUM_FILTERS):
                    grad_relu[b, max_indices[b, f], f] = grad_pooled[b, f]

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward conv
            grad_conv_flat = grad_conv.reshape(-1, NUM_FILTERS)  # (B*62, F)
            grad_W_conv = grad_conv_flat.T @ patches_flat + L2 * W_conv
            grad_b_conv = grad_conv_flat.sum(axis=0)

            # Grad patches (not needed for input gradient since we don't backprop further)

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x414E4F43  # "ANOC"
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    # All arrays as little-endian float32
    body = (W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *patches = malloc(K * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1,1]
        float in[64];
        for (int j = 0; j < d; j++) in[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution + ReLU
        int out_len = d - K + 1; // 62
        for (int f = 0; f < F; f++) {
            pooled[f] = -INFINITY; // for max pooling
        }
        for (int p = 0; p < out_len; p++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += in[p + kk] * W_conv[f * K + kk];
                }
                float val = sum > 0.0f ? sum : 0.0f;
                if (val > pooled[f]) pooled[f] = val;
            }
        }

        // Fully connected
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_fc[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(patches);
    free(conv_out);
    free(pooled);
    free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```