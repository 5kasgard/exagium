```hypothesis
Family: label-cnn1d — a tiny 1D CNN (8 filters, kernel 5, global max-pool, linear head) on per-byte z-scored inputs.
Why: Anomalies are local (spikes) or global (level/frequency shifts); a small convolutional front-end captures both with far fewer ops than an MLP on one-hot bytes.
Failure signal: dev accuracy ≤ label-linear (≈0.9695) or instructions/item > 20k.
```

```python
import json, math, struct, sys

import numpy as np

# Architecture
C_OUT = 8          # number of conv filters
K = 5              # kernel size
PAD = K // 2       # same padding
HIDDEN = C_OUT     # after global max-pool
CLASSES = 2
SEED = 1
LR = 1e-3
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
    d = card["input"]["bytes"]          # 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-byte z-scoring (ordinal only per card)
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    X_norm = ((X - mu) / sd).astype(np.float32)   # (n, d)

    rng = np.random.default_rng(SEED)

    # Conv weights: (C_OUT, K)
    W_conv = (rng.uniform(-1, 1, (C_OUT, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(C_OUT, np.float32)
    # Linear head: (HIDDEN, CLASSES)
    W_lin = (rng.uniform(-1, 1, (HIDDEN, CLASSES)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b_lin = np.zeros(CLASSES, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]                 # (B, d)
            yy = y[idx]

            # ---- Forward ----
            # Conv1D with same padding
            B = x.shape[0]
            x_pad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')   # (B, d+2*pad)
            # im2col: (B, d, K)
            col = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (B, d, K)
            conv_out = col @ W_conv.T + b_conv      # (B, d, C_OUT)
            conv_out = np.maximum(conv_out, 0)      # ReLU
            # Global max pooling over time
            pooled = conv_out.max(axis=1)           # (B, C_OUT)
            logits = pooled @ W_lin + b_lin         # (B, CLASSES)

            # Softmax + CE gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs.copy()
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B

            # ---- Backward ----
            # Linear head
            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin.T

            # Max-pool backward: route gradient to max positions
            max_mask = (conv_out == pooled[:, None, :])   # (B, d, C_OUT)
            grad_conv = np.zeros_like(conv_out)
            grad_conv[max_mask] = grad_pooled.repeat(d).reshape(B, d, C_OUT)[max_mask]

            # ReLU backward
            grad_conv[conv_out == 0] = 0

            # Conv backward
            # grad_W_conv: (C_OUT, K)  = sum_B sum_d grad_conv[:,:,c] * col[:,:,k]
            grad_W_conv = np.einsum('bdk,bdc->ck', col, grad_conv) + L2 * W_conv
            grad_b_conv = grad_conv.sum(axis=(0,1))

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ---- Export weights ----
    # File format (little-endian):
    #   magic: 0x434E4E31 ('CNN1')
    #   int32: d, C_OUT, K, CLASSES
    #   float32: mu[d], sd[d]
    #   float32: W_conv[C_OUT*K], b_conv[C_OUT]
    #   float32: W_lin[HIDDEN*CLASSES], b_lin[CLASSES]
    magic = 0x434E4E31
    out = struct.pack("<5i", magic, d, C_OUT, K, CLASSES)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C_OUT = hd[2], K = hd[3], CLASSES = hd[4];
    int PAD = K / 2;
    int expected = 20 + 4L * (d + d + C_OUT * K + C_OUT + C_OUT * CLASSES + CLASSES);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %d\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (long)C_OUT * K;
    const float *W_lin = b_conv + C_OUT;
    const float *b_lin = W_lin + (long)C_OUT * CLASSES;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *x_norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * C_OUT);
    float *pooled = malloc(sizeof(float) * C_OUT);
    float *logits = malloc(sizeof(float) * CLASSES);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mu[j]) / sd[j];

        // Conv1D with same padding (manual im2col)
        for (int c = 0; c < C_OUT; c++) {
            for (int t = 0; t < d; t++) {
                float acc = b_conv[c];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    acc += val * W_conv[(long)c * K + kk];
                }
                conv_out[(long)t * C_OUT + c] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // Global max pooling
        for (int c = 0; c < C_OUT; c++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[(long)t * C_OUT + c];
                if (v > mx) mx = v;
            }
            pooled[c] = mx;
        }

        // Linear head
        for (int cl = 0; cl < CLASSES; cl++) {
            float acc = b_lin[cl];
            for (int c = 0; c < C_OUT; c++) acc += pooled[c] * W_lin[(long)c * CLASSES + cl];
            logits[cl] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int cl = 1; cl < CLASSES; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```