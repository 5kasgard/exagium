```hypothesis
Family: label-conv1d. A 1D convolutional layer (16 filters, kernel 5) with ReLU and global max pooling, followed by a linear layer. Captures local temporal patterns (spikes, level shifts, frequency changes) better than per-position linear model. Fails if anomalies require long-range context or if 16 filters are insufficient.
```

```python
"""label-conv1d: 1D conv + max pool + linear for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on validation split)
H = 16          # number of conv filters
K = 5           # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    d = card["input"]["bytes"]
    assert d == 64
    n = X_bytes.shape[0]

    # Per-position normalization (using all training data)
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mu) / sd  # (n, d)

    rng = np.random.default_rng(SEED)
    # Initialize parameters
    # conv_W: (H, K), conv_b: (H,)
    # fc_W: (H, C), fc_b: (C,)
    scale_conv = math.sqrt(2.0 / K)  # He init for ReLU
    conv_W = rng.normal(0, scale_conv, (H, K)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    scale_fc = math.sqrt(2.0 / H)
    fc_W = rng.normal(0, scale_fc, (H, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    L_out = d - K + 1
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # Forward
            # conv_out: (B, H, L_out)
            conv_out = np.zeros((B, H, L_out), dtype=np.float32)
            for h in range(H):
                for k in range(K):
                    conv_out[:, h, :] += x[:, k:k+L_out][:, None, :] * conv_W[h, k]  # broadcasting
                conv_out[:, h, :] += conv_b[h]
            relu = np.maximum(conv_out, 0)
            pool = relu.max(axis=2)          # (B, H)
            logits = pool @ fc_W + fc_b      # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B           # (B, C)

            # Backward
            # fc_W, fc_b
            grad_fc_W = pool.T @ grad_logits + L2 * fc_W   # (H, C)
            grad_fc_b = grad_logits.sum(axis=0)            # (C,)

            # pool gradient
            grad_pool = grad_logits @ fc_W.T               # (B, H)

            # relu gradient
            grad_relu = grad_pool[:, :, None] * (conv_out > 0)   # (B, H, L_out)

            # conv gradient
            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = np.zeros_like(conv_b)
            for h in range(H):
                for k in range(K):
                    # x[:, k:k+L_out] shape (B, L_out)
                    # grad_relu[:, h, :] shape (B, L_out)
                    grad_conv_W[h, k] = np.sum(x[:, k:k+L_out] * grad_relu[:, h, :]) + L2 * conv_W[h, k]
                grad_conv_b[h] = np.sum(grad_relu[:, h, :])

            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434E5631  # 'CNV1'
    header = struct.pack("<5i", magic, d, H, C, K)
    # Order: mean[d], std[d], conv_W[H*K], conv_b[H], fc_W[H*C], fc_b[C]
    body = (mu.tobytes() + sd.tobytes() +
            conv_W.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            fc_W.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte (class 0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || C != 2 || H <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights config\n"); return 3; }
    int L_out = d - K + 1;
    long expected = 20L + 4L * (d + d + (long)H * K + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)H * K;
    const float *fc_W = conv_b + H;
    const float *fc_b = fc_W + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *pool = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU + max pooling
        for (int h = 0; h < H; h++) {
            float max_val = -1e30f;
            for (int p = 0; p < L_out; p++) {
                float sum = conv_b[h];
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[p + kk] * conv_W[h * K + kk];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > max_val) max_val = relu;
            }
            pool[h] = max_val;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int h = 0; h < H; h++) {
                sum += pool[h] * fc_W[h * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(norm); free(pool); free(logits);
    return 0;
}
```