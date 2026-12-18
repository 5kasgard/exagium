```hypothesis
Family: label-cnn1d (tiny 1D CNN for time-series anomaly detection).
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a 1D convolution with ReLU and max-pooling captures them better than per-byte linear models. The network has ~500 parameters (conv: 8x1x3, FC: 256x2), fits in L1 cache, and adds only ~2k FLOPs/item.
Failure: If dev accuracy does not exceed label-linear by ≥0.5% absolute, the extra complexity is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences (anomaly detection).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input (1, L) -> Conv1d(8, k=3, pad=1) -> ReLU -> MaxPool(2) -> Flatten -> FC(2) -> Softmax.
Exported weights: magic 0x434E4E31, L, C_in, C_out, K, P, C; then float32 arrays in order:
conv_w [C_out, C_in, K], conv_b [C_out], fc_w [C_out*(L//P), C], fc_b [C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CONV_OUT = 8
KERNEL = 3
POOL = 2
PAD = 1  # (KERNEL-1)//2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def conv1d_forward(x, w, b):
    # x: (N, C_in, L), w: (C_out, C_in, K), b: (C_out,)
    N, C_in, L = x.shape
    C_out, _, K = w.shape
    assert K == 2 * PAD + 1
    out = np.zeros((N, C_out, L), dtype=np.float32)
    for n in range(N):
        for c_out in range(C_out):
            out[n, c_out] = b[c_out]
            for c_in in range(C_in):
                # manual convolution with padding
                for i in range(L):
                    val = 0.0
                    for k in range(K):
                        idx = i - PAD + k
                        if 0 <= idx < L:
                            val += x[n, c_in, idx] * w[c_out, c_in, k]
                    out[n, c_out, i] += val
    return out


def conv1d_backward(grad_out, x, w):
    # grad_out: (N, C_out, L), x: (N, C_in, L), w: (C_out, C_in, K)
    N, C_in, L = x.shape
    C_out, _, K = w.shape
    grad_x = np.zeros_like(x)
    grad_w = np.zeros_like(w)
    grad_b = np.zeros(C_out, dtype=np.float32)
    for n in range(N):
        for c_out in range(C_out):
            grad_b[c_out] += grad_out[n, c_out].sum()
            for c_in in range(C_in):
                for i in range(L):
                    g = grad_out[n, c_out, i]
                    for k in range(K):
                        idx = i - PAD + k
                        if 0 <= idx < L:
                            grad_x[n, c_in, idx] += g * w[c_out, c_in, k]
                            grad_w[c_out, c_in, k] += g * x[n, c_in, idx]
    return grad_x, grad_w, grad_b


def maxpool_forward(x, pool_size):
    N, C, L = x.shape
    assert L % pool_size == 0
    L_out = L // pool_size
    out = np.zeros((N, C, L_out), dtype=np.float32)
    argmax = np.zeros((N, C, L_out), dtype=np.int32)
    for n in range(N):
        for c in range(C):
            for i in range(L_out):
                start = i * pool_size
                window = x[n, c, start:start + pool_size]
                m = window.max()
                out[n, c, i] = m
                argmax[n, c, i] = start + np.argmax(window)
    return out, argmax


def maxpool_backward(grad_out, argmax, x_shape):
    N, C, L = x_shape
    _, _, L_out = grad_out.shape
    grad_x = np.zeros(x_shape, dtype=np.float32)
    pool_size = L // L_out
    for n in range(N):
        for c in range(C):
            for i in range(L_out):
                idx = argmax[n, c, i]
                grad_x[n, c, idx] += grad_out[n, c, i]
    return grad_x


def fc_forward(x, w, b):
    # x: (N, D), w: (D, C), b: (C,)
    return x @ w + b


def fc_backward(grad_out, x, w):
    # grad_out: (N, C), x: (N, D), w: (D, C)
    grad_x = grad_out @ w.T
    grad_w = x.T @ grad_out
    grad_b = grad_out.sum(axis=0)
    return grad_x, grad_w, grad_b


def softmax_crossentropy(logits, y):
    # logits: (N, C), y: (N,) int
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    grad = probs
    grad[np.arange(N), y] -= 1.0
    grad /= N
    return loss, grad.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    L = card["input"]["bytes"]
    C = card["classes"]
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, L)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]
    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5
    X = X[:, None, :]  # (N, 1, L)

    # Model parameters
    rng = np.random.default_rng(SEED)
    # Conv
    conv_w = (rng.uniform(-1, 1, (CONV_OUT, 1, KERNEL)) * math.sqrt(6.0 / (1 * KERNEL))).astype(np.float32)
    conv_b = np.zeros(CONV_OUT, dtype=np.float32)
    # FC input size after pool
    L_pool = L // POOL
    fc_in = CONV_OUT * L_pool
    fc_w = (rng.uniform(-1, 1, (fc_in, C)) * math.sqrt(6.0 / fc_in)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for ep in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]

            # Forward
            h1 = conv1d_forward(x, conv_w, conv_b)
            h1_relu = np.maximum(h1, 0)
            h2, argmax = maxpool_forward(h1_relu, POOL)
            h2_flat = h2.reshape(len(idx), -1)
            logits = fc_forward(h2_flat, fc_w, fc_b)
            loss, grad_logits = softmax_crossentropy(logits, yy)

            # Backward
            grad_h2_flat, grad_fc_w, grad_fc_b = fc_backward(grad_logits, h2_flat, fc_w)
            grad_h2 = grad_h2_flat.reshape(h2.shape)
            grad_h1_relu = maxpool_backward(grad_h2, argmax, h1_relu.shape)
            grad_h1 = grad_h1_relu * (h1 > 0)
            grad_x, grad_conv_w, grad_conv_b = conv1d_backward(grad_h1, x, conv_w)

            # L2 regularization gradients
            grad_conv_w += L2 * conv_w
            grad_fc_w += L2 * fc_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<7i", magic, L, 1, CONV_OUT, KERNEL, POOL, C)
    body = (
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: L bytes (quantized time series). Output record: 1 byte class (0/1).
 * Weights format: magic 0x434E4E31, L, C_in, C_out, K, P, C;
 * float32 conv_w[C_out][C_in][K], conv_b[C_out], fc_w[C_out*(L/P)][C], fc_b[C]. */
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
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int L = hd[1], C_in = hd[2], C_out = hd[3], K = hd[4], P = hd[5], C = hd[6];
    if (C_in != 1 || C != 2 || K != 3 || P != 2 || L != 64) { fprintf(stderr, "unsupported architecture\n"); return 3; }
    int L_pool = L / P;
    int fc_in = C_out * L_pool;
    long expected = 28 + 4L * ( (long)C_out * C_in * K + C_out + (long)fc_in * C + C );
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 7);
    const float *conv_b = conv_w + (long)C_out * C_in * K;
    const float *fc_w = conv_b + C_out;
    const float *fc_b = fc_w + (long)fc_in * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * C_out * L);
    float *pool_out = malloc(sizeof(float) * C_out * L_pool);
    float *fc_in_buf = malloc(sizeof(float) * fc_in);
    float *logits = malloc(sizeof(float) * C);
    int *argmax = malloc(sizeof(int) * C_out * L_pool);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // Normalize input to [-1,1]
        float in_buf[64];
        for (int j = 0; j < L; j++) in_buf[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1d with padding=1 (K=3)
        for (int c_out = 0; c_out < C_out; c_out++) {
            for (int t = 0; t < L; t++) {
                float sum = conv_b[c_out];
                for (int c_in = 0; c_in < C_in; c_in++) {
                    for (int kk = 0; kk < K; kk++) {
                        int idx = t - 1 + kk;  // PAD=1
                        if (idx >= 0 && idx < L) {
                            sum += in_buf[idx] * conv_w[(c_out * C_in + c_in) * K + kk];
                        }
                    }
                }
                conv_out[c_out * L + t] = sum;
            }
        }

        // ReLU + MaxPool (pool size 2)
        for (int c_out = 0; c_out < C_out; c_out++) {
            for (int p = 0; p < L_pool; p++) {
                float maxv = -1e30f;
                int maxidx = 0;
                for (int s = 0; s < P; s++) {
                    int t = p * P + s;
                    float v = conv_out[c_out * L + t];
                    if (v > 0) v = v; else v = 0;  // ReLU
                    if (v > maxv) { maxv = v; maxidx = t; }
                }
                pool_out[c_out * L_pool + p] = maxv;
                argmax[c_out * L_pool + p] = maxidx;
            }
        }

        // Flatten and FC
        for (int c = 0; c < C; c++) logits[c] = fc_b[c];
        for (int d = 0; d < fc_in; d++) {
            float v = pool_out[d];
            for (int c = 0; c < C; c++) logits[c] += v * fc_w[d * C + c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```