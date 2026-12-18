```hypothesis
Family: label-1dcnn (1D convolutional network with global average pooling). The anomaly task involves local temporal patterns (spikes, level shifts, frequency changes) that a linear model on per-time-step features cannot capture well. A small 1D CNN with kernel size 3 and 16 filters can learn these patterns while remaining extremely fast at inference (a few hundred FLOPs per item). If dev accuracy does not exceed label-linear by at least 1%, the family does not justify its extra complexity.
```

```python
"""label-1dcnn: 1D CNN for fixed-size byte sequences (anomaly detection).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-timestep z-normalization -> Conv1D(16 filters, kernel=3, padding=same) -> ReLU
-> GlobalAveragePooling -> Dense(2) -> Softmax. Adam lr=1e-3, batch=64, epochs=min(100, ceil(600000/n)).
Weights file: magic 0x434E4E31, int32 d,C,F,K; float32 mean[d], std[d], conv_W[F][K], conv_b[F], dense_W[F][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
F = 16          # number of filters
K = 3           # kernel size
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
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalization statistics (per timestep)
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std               # (n, d)

    # Model parameters (float32)
    rng = np.random.default_rng(SEED)
    # Conv: He initialization for ReLU
    scale = math.sqrt(2.0 / (K * 1))
    conv_W = (rng.normal(0, scale, (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Dense: Xavier initialization
    scale2 = math.sqrt(2.0 / (F + C))
    dense_W = (rng.normal(0, scale2, (F, C))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, dense_W, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)
            b = x.shape[0]

            # ----- Forward -----
            # Pad input for same convolution: (b, d+2)
            x_pad = np.zeros((b, d + 2), np.float32)
            x_pad[:, 1:-1] = x
            # Conv output: (b, d, F)
            conv_out = np.zeros((b, d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x_pad[:, k:k+d] * conv_W[f, k]
            conv_out += conv_b
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling: (b, F)
            pool = relu_out.mean(axis=1)
            # Dense logits: (b, C)
            logits = pool @ dense_W + dense_b

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b                      # (b, C)

            # ----- Backward -----
            # Dense
            grad_dense_W = pool.T @ grad_logits          # (F, C)
            grad_dense_b = grad_logits.sum(axis=0)       # (C,)
            grad_pool = grad_logits @ dense_W.T          # (b, F)

            # Pooling (average over time)
            grad_relu = grad_pool[:, None, :] / d        # (b, 1, F) -> broadcast to (b, d, F)

            # ReLU
            grad_conv = grad_relu * (conv_out > 0)       # (b, d, F)

            # Convolution
            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                grad_conv_b[f] = grad_conv[:, :, f].sum()
                for k in range(K):
                    # x_pad[:, k:k+d] shape (b, d)
                    grad_conv_W[f, k] = (x_pad[:, k:k+d] * grad_conv[:, :, f]).sum()

            grads = [grad_conv_W, grad_conv_b, grad_dense_W, grad_dense_b]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # ----- Export weights -----
    # Layout: magic, d, C, F, K; mean[d], std[d], conv_W[F*K], conv_b[F], dense_W[F*C], dense_b[C]
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, C, F, K)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_W.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            dense_W.astype("<f4").tobytes() +
            dense_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-1dcnn inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class index (0 or 1). */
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
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || d != 64 || F != 16 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + F*K;
    const float *dense_W = conv_b + F;
    const float *dense_b = dense_W + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv1D + ReLU (padding=1, kernel=3)
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                // k=0 -> index t-1, k=1 -> t, k=2 -> t+1
                if (t > 0) sum += xn[t-1] * conv_W[f*K + 0];
                sum += xn[t] * conv_W[f*K + 1];
                if (t+1 < d) sum += xn[t+1] * conv_W[f*K + 2];
                conv_out[f*d + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float s = 0;
            for (int t = 0; t < d; t++) s += conv_out[f*d + t];
            pool[f] = s / d;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float s = dense_b[c];
            for (int f = 0; f < F; f++) s += pool[f] * dense_W[f*C + c];
            logits[c] = s;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```