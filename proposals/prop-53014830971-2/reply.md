```hypothesis
Family: label-cnn1d (1D convolutional network).  
Why: Anomalies are local (spikes) or spectral (frequency shifts) in 64-sample windows; a tiny 1D CNN with two conv layers (kernel=3, 8 channels each) + global average pooling can capture such patterns better than a linear per-byte model, while staying extremely lightweight (~250 params).  
Failure signal: If dev accuracy does not exceed label-linear by >0.5%, the model is too small or the quantization destroys the temporal structure a CNN needs.
```

```python
"""label-cnn1d: tiny 1D CNN for 64-byte ordinal sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,1) -> Conv1d(1,8,k=3,pad=1) -> ReLU -> Conv1d(8,8,k=3,pad=1) -> ReLU
-> GlobalAvgPool -> Linear(8,2). Deterministic (seed 1), Adam, 50 epochs, batch 64."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 50
L2 = 1e-5
CONV1_OUT = 8
CONV2_OUT = 8
KERNEL = 3
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def conv1d_forward(x, w, b, pad=1):
    # x: (B, C_in, L), w: (C_out, C_in, K), b: (C_out)
    B, C_in, L = x.shape
    C_out, _, K = w.shape
    assert K == 2*pad+1
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad)), mode='constant')
    out = np.zeros((B, C_out, L), dtype=np.float32)
    for c_out in range(C_out):
        for c_in in range(C_in):
            for k in range(K):
                out[:, c_out, :] += x_pad[:, c_in, k:k+L] * w[c_out, c_in, k]
        out[:, c_out, :] += b[c_out]
    return out

def conv1d_backward(dout, x, w, pad=1):
    # dout: (B, C_out, L), x: (B, C_in, L), w: (C_out, C_in, K)
    B, C_in, L = x.shape
    C_out, _, K = w.shape
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad)), mode='constant')
    dx_pad = np.zeros_like(x_pad)
    dw = np.zeros_like(w)
    db = dout.sum(axis=(0,2))
    for c_out in range(C_out):
        for c_in in range(C_in):
            for k in range(K):
                # gradient wrt weight
                dw[c_out, c_in, k] = np.sum(dout[:, c_out, :] * x_pad[:, c_in, k:k+L])
                # gradient wrt input
                dx_pad[:, c_in, k:k+L] += dout[:, c_out, :] * w[c_out, c_in, k]
    dx = dx_pad[:, :, pad:pad+L]
    return dx, dw, db

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64 and card["classes"] == 2

    # Per-position normalization (ordinal)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std
    X = X.reshape(n, 1, d)  # (B, 1, 64)

    rng = np.random.default_rng(SEED)
    # He initialization
    w1 = rng.normal(0, math.sqrt(2.0 / (1 * KERNEL)), (CONV1_OUT, 1, KERNEL)).astype(np.float32)
    b1 = np.zeros(CONV1_OUT, np.float32)
    w2 = rng.normal(0, math.sqrt(2.0 / (CONV1_OUT * KERNEL)), (CONV2_OUT, CONV1_OUT, KERNEL)).astype(np.float32)
    b2 = np.zeros(CONV2_OUT, np.float32)
    w3 = rng.normal(0, math.sqrt(2.0 / CONV2_OUT), (2, CONV2_OUT)).astype(np.float32)
    b3 = np.zeros(2, np.float32)

    params = [w1, b1, w2, b2, w3, b3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]
            B = len(idx)

            # Forward
            c1 = conv1d_forward(x, w1, b1)
            h1 = np.maximum(c1, 0)
            c2 = conv1d_forward(h1, w2, b2)
            h2 = np.maximum(c2, 0)
            pool = h2.mean(axis=2)  # (B, CONV2_OUT)
            logits = pool @ w3.T + b3  # (B, 2)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, 2)

            # Backward
            grad_pool = grad_logits @ w3  # (B, CONV2_OUT)
            grad_w3 = grad_logits.T @ pool + L2 * w3
            grad_b3 = grad_logits.sum(axis=0)

            grad_h2 = grad_pool[:, :, None] / d  # (B, CONV2_OUT, 1) broadcast to (B, CONV2_OUT, d)
            grad_h2 = grad_h2 * (h2 > 0)  # ReLU
            grad_h1, grad_w2, grad_b2 = conv1d_backward(grad_h2, h1, w2)
            grad_w2 += L2 * w2
            grad_h1 = grad_h1 * (h1 > 0)
            grad_x, grad_w1, grad_b1 = conv1d_backward(grad_h1, x, w1)
            grad_w1 += L2 * w1

            grads = [grad_w1, grad_b1, grad_w2, grad_b2, grad_w3, grad_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    # Header: magic, d, C, conv1_out, conv2_out, kernel
    header = struct.pack("<6I", MAGIC, d, 2, CONV1_OUT, CONV2_OUT, KERNEL)
    # Mean, std (d each)
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    # Conv1 w (CONV1_OUT,1,KERNEL), b (CONV1_OUT)
    body += w1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    # Conv2 w (CONV2_OUT,CONV1_OUT,KERNEL), b (CONV2_OUT)
    body += w2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    # Linear w (2,CONV2_OUT), b (2)
    body += w3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wbuf;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], CO1 = hd[3], CO2 = hd[4], K = hd[5];
    if (d != 64 || C != 2 || K != 3) { fprintf(stderr, "unexpected arch\n"); return 3; }
    int PAD = 1;
    long expected = 24
        + 2L * d * 4                          // mean, std
        + CO1 * 1 * K * 4 + CO1 * 4           // conv1 w, b
        + CO2 * CO1 * K * 4 + CO2 * 4         // conv2 w, b
        + C * CO2 * 4 + C * 4;                // linear w, b
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(wbuf + 24);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *w1 = ptr; ptr += CO1 * 1 * K;
    const float *b1 = ptr; ptr += CO1;
    const float *w2 = ptr; ptr += CO2 * CO1 * K;
    const float *b2 = ptr; ptr += CO2;
    const float *w3 = ptr; ptr += C * CO2;
    const float *b3 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf1 = malloc(CO1 * d * sizeof(float));
    float *buf2 = malloc(CO2 * d * sizeof(float));
    float *pool = malloc(CO2 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to float[64]
        float in[64];
        for (int j = 0; j < d; j++) in[j] = (xi[j] - mean[j]) / std[j];

        // Conv1: (1,64) -> (CO1,64)
        for (int c = 0; c < CO1; c++) {
            for (int t = 0; t < d; t++) {
                float sum = b1[c];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d)
                        sum += in[idx] * w1[(c * 1 + 0) * K + kk];
                }
                buf1[c * d + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Conv2: (CO1,64) -> (CO2,64)
        for (int c = 0; c < CO2; c++) {
            for (int t = 0; t < d; t++) {
                float sum = b2[c];
                for (int c_in = 0; c_in < CO1; c_in++) {
                    for (int kk = 0; kk < K; kk++) {
                        int idx = t + kk - PAD;
                        if (idx >= 0 && idx < d)
                            sum += buf1[c_in * d + idx] * w2[(c * CO1 + c_in) * K + kk];
                    }
                }
                buf2[c * d + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int c = 0; c < CO2; c++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += buf2[c * d + t];
            pool[c] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < CO2; u++) sum += pool[u] * w3[c * CO2 + u];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```