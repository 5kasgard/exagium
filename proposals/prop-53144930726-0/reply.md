```hypothesis
Family: label-cnn1d. A tiny 1D CNN (two 3×3 conv layers, 8 channels, global average pooling, linear head) captures local temporal patterns (spikes, level shifts, frequency changes) that a per-position linear model misses. The 64-sample quantized sinusoids have translation-invariant anomalies; convolutions exploit this with minimal parameters (~250 weights). If dev accuracy does not exceed label-linear by >0.5%, the family is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for 64-sample anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: input (64) -> norm -> Conv1d(1,8,k=3,pad=1) -> ReLU -> Conv1d(8,8,k=3,pad=1) -> ReLU -> GAP -> Linear(8,2).
Exported weights: magic 0x434E4E31, d=64, K=8, C=2; float32 mean[64], std[64], conv1_w[8,3], conv1_b[8], conv2_w[8,8,3], conv2_b[8], linear_w[8,2], linear_b[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 8          # channels
C = 2          # classes
D = 64         # input length

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def conv1d_forward(x, w, b):  # x: (N, Cin, L), w: (Cout, Cin, 3), b: (Cout,)
    N, Cin, L = x.shape
    Cout = w.shape[0]
    pad = 1
    xp = np.pad(x, ((0,0),(0,0),(pad,pad)), mode='edge')
    out = np.zeros((N, Cout, L), dtype=np.float32)
    for c_out in range(Cout):
        for c_in in range(Cin):
            out[:, c_out] += (xp[:, c_in, 0:L] * w[c_out, c_in, 0] +
                              xp[:, c_in, 1:L+1] * w[c_out, c_in, 1] +
                              xp[:, c_in, 2:L+2] * w[c_out, c_in, 2])
    out += b.reshape(1, Cout, 1)
    return out

def conv1d_backward(x, w, grad_out):  # returns grad_x, grad_w, grad_b
    N, Cin, L = x.shape
    Cout = w.shape[0]
    pad = 1
    xp = np.pad(x, ((0,0),(0,0),(pad,pad)), mode='edge')
    grad_x = np.zeros_like(x)
    grad_w = np.zeros_like(w)
    grad_b = grad_out.sum(axis=(0,2))
    for c_out in range(Cout):
        gw = grad_out[:, c_out]  # (N, L)
        grad_b[c_out] = gw.sum()
        for c_in in range(Cin):
            x_in = xp[:, c_in]  # (N, L+2)
            grad_w[c_out, c_in, 0] = (gw * x_in[:, 0:L]).sum()
            grad_w[c_out, c_in, 1] = (gw * x_in[:, 1:L+1]).sum()
            grad_w[c_out, c_in, 2] = (gw * x_in[:, 2:L+2]).sum()
            grad_x[:, c_in] += (gw * w[c_out, c_in, 0][:, None] * x_in[:, 0:L] +
                                gw * w[c_out, c_in, 1][:, None] * x_in[:, 1:L+1] +
                                gw * w[c_out, c_in, 2][:, None] * x_in[:, 2:L+2])
    return grad_x, grad_w, grad_b

def relu_forward(x):
    return np.maximum(x, 0)

def relu_backward(x, grad_out):
    return grad_out * (x > 0)

def gap_forward(x):  # (N, K, L) -> (N, K)
    return x.mean(axis=2)

def gap_backward(grad_out, L):  # grad_out (N, K) -> (N, K, L)
    return grad_out[:, :, None] / L

def linear_forward(x, w, b):  # x (N, K), w (K, C), b (C,)
    return x @ w + b

def linear_backward(x, w, grad_out):  # grad_out (N, C)
    grad_x = grad_out @ w.T
    grad_w = x.T @ grad_out
    grad_b = grad_out.sum(axis=0)
    return grad_x, grad_w, grad_b

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(probs[np.arange(N), y]).mean()
    grad = probs.copy()
    grad[np.arange(N), y] -= 1
    grad /= N
    return loss, grad

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # normalization stats on all training data
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    X_norm = (X - mean) / std  # (n, 64)
    X_norm = X_norm[:, None, :]  # (n, 1, 64)

    # initialize weights
    conv1_w = (rng.normal(0, math.sqrt(2.0 / 3), (K, 1, 3))).astype(np.float32)
    conv1_b = np.zeros(K, np.float32)
    conv2_w = (rng.normal(0, math.sqrt(2.0 / (3*K)), (K, K, 3))).astype(np.float32)
    conv2_b = np.zeros(K, np.float32)
    linear_w = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv1_w, conv1_b, conv2_w, conv2_b, linear_w, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]
            yy = y[idx]

            # forward
            c1 = conv1d_forward(x, conv1_w, conv1_b)
            r1 = relu_forward(c1)
            c2 = conv1d_forward(r1, conv2_w, conv2_b)
            r2 = relu_forward(c2)
            gap = gap_forward(r2)
            logits = linear_forward(gap, linear_w, linear_b)

            loss, grad = softmax_cross_entropy(logits, yy)

            # backward
            grad_gap, grad_linear_w, grad_linear_b = linear_backward(gap, linear_w, grad)
            grad_r2 = gap_backward(grad_gap, D)
            grad_r2 = relu_backward(r2, grad_r2)
            grad_r1, grad_conv2_w, grad_conv2_b = conv1d_backward(r1, conv2_w, grad_r2)
            grad_r1 = relu_backward(r1, grad_r1)
            _, grad_conv1_w, grad_conv1_b = conv1d_backward(x, conv1_w, grad_r1)

            grads = [grad_conv1_w, grad_conv1_b, grad_conv2_w, grad_conv2_b, grad_linear_w, grad_linear_b]
            # add L2
            for i, p in enumerate(params):
                grads[i] += L2 * p

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            conv1_w, conv1_b, conv2_w, conv2_b, linear_w, linear_b = params

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<4i", magic, D, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv1_w.astype("<f4").tobytes()
    out += conv1_b.astype("<f4").tobytes()
    out += conv2_w.astype("<f4").tobytes()
    out += conv2_b.astype("<f4").tobytes()
    out += linear_w.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + (size_t)d * 2 * 4 + (size_t)K * 3 * 4 + (size_t)K * 4
                    + (size_t)K * K * 3 * 4 + (size_t)K * 4 + (size_t)K * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *conv1_w = std + d;
    const float *conv1_b = conv1_w + K * 3;
    const float *conv2_w = conv1_b + K;
    const float *conv2_b = conv2_w + K * K * 3;
    const float *linear_w = conv2_b + K;
    const float *linear_b = linear_w + K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_buf[64];
    float c1_buf[8][64];
    float c2_buf[8][64];
    float gap_buf[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) in_buf[j] = (xi[j] - mean[j]) / std[j];

        // conv1: 1->8, kernel 3, pad 1
        for (int oc = 0; oc < K; oc++) {
            const float *w = conv1_w + oc * 3;
            float b = conv1_b[oc];
            for (int t = 0; t < d; t++) {
                float sum = b;
                int t0 = t - 1;
                if (t0 < 0) t0 = 0;
                if (t0 >= d) t0 = d - 1;
                sum += in_buf[t0] * w[0];
                sum += in_buf[t] * w[1];
                int t2 = t + 1;
                if (t2 < 0) t2 = 0;
                if (t2 >= d) t2 = d - 1;
                sum += in_buf[t2] * w[2];
                c1_buf[oc][t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // conv2: 8->8, kernel 3, pad 1
        for (int oc = 0; oc < K; oc++) {
            const float *w = conv2_w + oc * K * 3;
            float b = conv2_b[oc];
            for (int t = 0; t < d; t++) {
                float sum = b;
                int t0 = t - 1;
                if (t0 < 0) t0 = 0;
                if (t0 >= d) t0 = d - 1;
                int t2 = t + 1;
                if (t2 < 0) t2 = 0;
                if (t2 >= d) t2 = d - 1;
                for (int ic = 0; ic < K; ic++) {
                    const float *wic = w + ic * 3;
                    sum += c1_buf[ic][t0] * wic[0];
                    sum += c1_buf[ic][t] * wic[1];
                    sum += c1_buf[ic][t2] * wic[2];
                }
                c2_buf[oc][t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pooling
        for (int oc = 0; oc < K; oc++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += c2_buf[oc][t];
            gap_buf[oc] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int oc = 0; oc < K; oc++) sum += gap_buf[oc] * linear_w[oc * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```