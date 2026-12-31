```hypothesis
A 1D CNN with 8 filters (kernel 5), global average pooling, and a linear head captures local anomaly patterns (spikes, frequency shifts) better than a linear model while staying extremely fast (~5k ops/item). If dev accuracy doesn't exceed 0.988, the anomalies likely need longer-range context or the model lacks capacity.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
H = 8          # number of filters
K = 5          # kernel size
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]          # 64
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Per-position normalization (z-score)
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (n, d) float64

    # Model parameters (float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (H, K))).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / (H + C)), (H, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Adam constants
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Precompute sliding windows for convolution? We'll loop over positions.
    L_out = d - K + 1  # 60

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx].astype(np.float32)   # (b, d)
            yy = y[idx]
            b = x.shape[0]

            # Forward
            conv_out = np.zeros((b, H, L_out), np.float32)
            for p in range(L_out):
                conv_out[:, :, p] = x[:, p:p+K] @ conv_w.T + conv_b
            relu_out = np.maximum(conv_out, 0)
            pool = relu_out.mean(axis=2)               # (b, H)
            logits = pool @ lin_w + lin_b              # (b, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            dlogits = probs / b                        # (b, C)

            # Backward
            dlin_w = pool.T @ dlogits + L2 * lin_w
            dlin_b = dlogits.sum(axis=0)
            dpool = dlogits @ lin_w.T                  # (b, H)
            drelu = dpool[:, :, None] * (relu_out > 0) # (b, H, L_out)

            dconv_b = drelu.sum(axis=(0, 2))
            dconv_w = np.zeros_like(conv_w)
            for p in range(L_out):
                dconv_w += drelu[:, :, p].T @ x[:, p:p+K]
            dconv_w += L2 * conv_w

            grads = [dconv_w, dconv_b, dlin_w, dlin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights file
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, H, C, K)
    body = (
        mean.astype(np.float32).tobytes() +
        std.astype(np.float32).tobytes() +
        conv_w.tobytes() +
        conv_b.tobytes() +
        lin_w.tobytes() +
        lin_b.tobytes()
    )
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || C != 2 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (d + d + (long)H * K + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)H * K;
    const float *lin_w  = conv_b + H;
    const float *lin_b  = lin_w  + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float norm[64];
    float conv_out[8][60];   // H=8, L_out=60
    float pool[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++)
            norm[j] = (xi[j] - mean[j]) / std[j];

        // Convolution + ReLU
        for (int h = 0; h < H; h++) {
            const float *w = conv_w + h * K;
            float b = conv_b[h];
            for (int p = 0; p < 60; p++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++)
                    sum += norm[p + kk] * w[kk];
                conv_out[h][p] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int h = 0; h < H; h++) {
            float sum = 0;
            for (int p = 0; p < 60; p++) sum += conv_out[h][p];
            pool[h] = sum / 60.0f;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int h = 0; h < H; h++)
                sum += pool[h] * lin_w[h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```