```hypothesis
Family: label-tcn1 (Temporal ConvNet, 1 layer). Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that 1D convolutions detect better than per-position independent features. A shallow TCN with 8 filters, kernel 5, global max-pooling, and linear output (~200 params) should beat linear accuracy at similar CPU cost. Failure: if dev accuracy ≤ label-linear or instructions/item > 2× linear.
```

```python
"""label-tcn1: 1D Conv (8 filters, kernel 5) + ReLU + GlobalMaxPool + Linear for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only. Exports custom binary format."""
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
KERNEL = 5
PAD = KERNEL // 2  # 2
MAGIC = 0x54434E31  # "TCN1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """Return dlogits = softmax(logits) - one_hot(y), averaged over batch."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    C = card["classes"]
    H = N_FILTERS
    K = KERNEL

    # Per-position z-scoring stats (fixed, not learned)
    rng = np.random.default_rng(SEED)
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mean) / std)  # (n, d)

    # Initialize parameters
    # conv_w: (H, K), conv_b: (H,), fc_w: (H, C), fc_b: (C,)
    conv_w = (rng.uniform(-1, 1, (H, K)) * math.sqrt(6.0 / (K * 1))).astype(np.float32)  # fan_in = K*1
    conv_b = np.zeros(H, np.float32)
    fc_w = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    param_names = ["conv_w", "conv_b", "fc_w", "fc_b"]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Pre-pad once
    X_pad = np.pad(X, ((0,0), (PAD, PAD)), mode='constant')  # (n, d + 2*PAD)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_pad[idx]          # (b, d+4)
            yb = y[idx]
            b = len(yb)

            # Forward
            # Conv: (b, d, H)
            conv_out = np.zeros((b, d, H), np.float32)
            for h in range(H):
                for k in range(K):
                    conv_out[:, :, h] += xb[:, k:k+d] * conv_w[h, k]
            conv_out += conv_b
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max pool over time
            pooled = np.max(relu_out, axis=1)  # (b, H)
            # Linear
            logits = pooled @ fc_w + fc_b       # (b, C)

            # Loss gradient
            dlogits = softmax_cross_entropy_grad(logits, yb)  # (b, C)

            # Backward
            # fc
            dfc_w = pooled.T @ dlogits + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpooled = dlogits @ fc_w.T  # (b, H)

            # Max pool: gradient routes to argmax positions
            drelu = np.zeros_like(relu_out)
            for i in range(b):
                for h in range(H):
                    t_max = np.argmax(relu_out[i, :, h])
                    drelu[i, t_max, h] = dpooled[i, h]

            # ReLU
            drelu *= (conv_out > 0)

            # Conv
            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for h in range(H):
                dconv_b[h] = drelu[:, :, h].sum() + L2 * conv_b[h]
                for k in range(K):
                    dconv_w[h, k] = (xb[:, k:k+d] * drelu[:, :, h]).sum() + L2 * conv_w[h, k]

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Format: magic, d, H, C, mean[d], std[d], conv_w[H][K], conv_b[H], fc_w[H][C], fc_b[C]
    expected = 16 + 4*(d*2 + H*K + H + H*C + C)
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    assert len(out) == expected, f"size mismatch {len(out)} != {expected}"
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * 1D Conv (8 filters, kernel 5) + ReLU + GlobalMaxPool + Linear. C11, libc+libm only. */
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
    if (nw < 16 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    const int K = 5, PAD = 2;
    if (C < 1 || C > 256 || d != 64 || H != 8) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (d*2 + H*K + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + H * K;
    const float *fc_w = conv_b + H;
    const float *fc_b = fc_w + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64 + 4];           // padded input
    float conv_out[64];        // per-filter, reused
    float pooled[8];           // max over time per filter
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score and pad
        for (int j = 0; j < PAD; j++) z[j] = 0.0f;
        for (int j = 0; j < d; j++) z[PAD + j] = (xi[j] - mean[j]) / std[j];
        for (int j = 0; j < PAD; j++) z[PAD + d + j] = 0.0f;

        // For each filter: conv + ReLU + max pool
        for (int h = 0; h < H; h++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float acc = conv_b[h];
                for (int kk = 0; kk < K; kk++) {
                    acc += z[t + kk] * conv_w[h * K + kk];
                }
                float relu = acc > 0.0f ? acc : 0.0f;
                if (relu > maxv) maxv = relu;
            }
            pooled[h] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int h = 0; h < H; h++) acc += pooled[h] * fc_w[h * C + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```