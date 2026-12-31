```hypothesis
Family: label-cnn1d (tiny 1D CNN with two conv layers + global pooling).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that per-position linear models cannot capture. A 1D CNN with small kernels learns translation-invariant detectors for these patterns.  
Failure signal: Dev accuracy does not exceed label-linear by ≥0.5% (absolute) or inference cost exceeds 100k cycles/item.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
train.py card.json train.in train.key weights.bin
Architecture: input 64x1 -> Conv1d(1,8,k=5,pad=2) ReLU -> Conv1d(8,16,k=5,pad=2) ReLU
              GlobalAvgPool -> Linear(16,2). All float32.
Training: Adam lr=1e-3, L2=1e-4, batch=64, epochs=200, seed=1.
Weights format: magic 0x314E4E43 ('CNN1'), then int32 dims, then float32 arrays in order:
  conv1_w[k, c_in, c_out], conv1_b[c_out], conv2_w[k, c_in, c_out], conv2_b[c_out],
  linear_w[c_in, c_out], linear_b[c_out]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 200
# fixed architecture
L, C_IN = 64, 1
K1, C1 = 5, 8
K2, C2 = 5, 16
C_OUT = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col_1d(x, k, pad):  # x: (N, L, C_in) -> (N*L, k*C_in)
    N, L, C_in = x.shape
    x_pad = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, (k, C_in), axis=(1,2))
    # cols shape (N, L, k, C_in)
    return cols.reshape(N*L, k*C_in)

def col2im_1d(cols, N, L, C_in, k, pad):  # cols (N*L, k*C_in) -> grad_x (N, L+2*pad, C_in)
    # Not needed for input grad if we only need weight/bias grads? Actually we need grad for previous layer.
    # We'll implement a simple loop for backward since sizes are tiny.
    pass  # We'll do direct conv backward for simplicity.

def conv1d_forward(x, w, b, pad):  # x: (N, L, C_in), w: (k, C_in, C_out), b: (C_out)
    N, L, C_in = x.shape
    k = w.shape[0]
    x_col = im2col_1d(x, k, pad)  # (N*L, k*C_in)
    w_mat = w.reshape(k*C_in, -1)  # (k*C_in, C_out)
    out = x_col @ w_mat + b  # (N*L, C_out)
    return out.reshape(N, L, -1)

def conv1d_backward(x, w, grad_out, pad):  # grad_out: (N, L, C_out)
    N, L, C_in = x.shape
    k = w.shape[0]
    # grad_w: (k, C_in, C_out)
    x_col = im2col_1d(x, k, pad)  # (N*L, k*C_in)
    grad_out_flat = grad_out.reshape(N*L, -1)  # (N*L, C_out)
    grad_w = x_col.T @ grad_out_flat  # (k*C_in, C_out)
    grad_w = grad_w.reshape(k, C_in, -1)
    grad_b = grad_out_flat.sum(axis=0)  # (C_out,)
    # grad_x: (N, L, C_in)
    w_mat = w.reshape(k*C_in, -1)
    grad_x_col = grad_out_flat @ w_mat.T  # (N*L, k*C_in)
    # Now we need to scatter-add grad_x_col back to input positions with padding.
    # Since sizes are small, we can use a simple loop.
    grad_x_pad = np.zeros((N, L + 2*pad, C_in), dtype=np.float32)
    # For each output position l (0..L-1), the column corresponds to input window l:l+k.
    # We'll accumulate.
    for n in range(N):
        for l in range(L):
            window_grad = grad_x_col[n*L + l].reshape(k, C_in)
            grad_x_pad[n, l:l+k, :] += window_grad
    grad_x = grad_x_pad[:, pad:pad+L, :]
    return grad_x, grad_w, grad_b

def linear_forward(x, w, b):  # x: (N, D), w: (D, C_out), b: (C_out)
    return x @ w + b

def linear_backward(x, grad_out):  # x: (N, D), grad_out: (N, C_out)
    grad_w = x.T @ grad_out
    grad_b = grad_out.sum(axis=0)
    grad_x = grad_out @ w.T
    return grad_x, grad_w, grad_b

def relu(x):
    return np.maximum(x, 0)

def relu_grad(x, grad_out):
    return grad_out * (x > 0)

def softmax_crossentropy_grad(logits, y):  # logits (N, C), y (N,)
    N = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert X_bytes.shape[1] == L
    # normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5
    X = X[:, :, None]  # (N, L, 1)

    rng = np.random.default_rng(SEED)
    # init weights
    conv1_w = (rng.uniform(-1, 1, (K1, C_IN, C1)) * math.sqrt(6.0 / (K1 * C_IN))).astype(np.float32)
    conv1_b = np.zeros(C1, np.float32)
    conv2_w = (rng.uniform(-1, 1, (K2, C1, C2)) * math.sqrt(6.0 / (K2 * C1))).astype(np.float32)
    conv2_b = np.zeros(C2, np.float32)
    linear_w = (rng.uniform(-1, 1, (C2, C_OUT)) * math.sqrt(6.0 / C2)).astype(np.float32)
    linear_b = np.zeros(C_OUT, np.float32)

    params = [conv1_w, conv1_b, conv2_w, conv2_b, linear_w, linear_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    N = X.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]

            # forward
            h1 = conv1d_forward(x, conv1_w, conv1_b, pad=2)
            a1 = relu(h1)
            h2 = conv1d_forward(a1, conv2_w, conv2_b, pad=2)
            a2 = relu(h2)
            # global avg pool
            pool = a2.mean(axis=1)  # (B, C2)
            logits = linear_forward(pool, linear_w, linear_b)

            # loss grad
            grad_logits = softmax_crossentropy_grad(logits, yy)

            # backward
            grad_pool, grad_linear_w, grad_linear_b = linear_backward(pool, grad_logits)
            grad_a2 = grad_pool[:, None, :] / L  # (B, 1, C2) broadcast to (B, L, C2)
            grad_h2 = relu_grad(a2, grad_a2)
            grad_a1, grad_conv2_w, grad_conv2_b = conv1d_backward(a1, conv2_w, grad_h2, pad=2)
            grad_h1 = relu_grad(a1, grad_a1)
            grad_x, grad_conv1_w, grad_conv1_b = conv1d_backward(x, conv1_w, grad_h1, pad=2)

            grads = [grad_conv1_w, grad_conv1_b, grad_conv2_w, grad_conv2_b, grad_linear_w, grad_linear_b]
            # L2 regularization
            for i, p in enumerate(params):
                grads[i] += L2 * p

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, L, C_IN, K1, C1, K2, C2, C_OUT
    header = struct.pack("<8i", 0x314E4E43, L, C_IN, K1, C1, K2, C2, C_OUT)
    # flatten in order
    flat = b""
    flat += conv1_w.astype("<f4").tobytes()
    flat += conv1_b.astype("<f4").tobytes()
    flat += conv2_w.astype("<f4").tobytes()
    flat += conv2_b.astype("<f4").tobytes()
    flat += linear_w.astype("<f4").tobytes()
    flat += linear_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + flat)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 32) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x314E4E43) { fprintf(stderr, "bad magic\n"); return 3; }
    int L = hd[1], C_IN = hd[2], K1 = hd[3], C1 = hd[4], K2 = hd[5], C2 = hd[6], C_OUT = hd[7];
    if (L != 64 || C_IN != 1 || K1 != 5 || C1 != 8 || K2 != 5 || C2 != 16 || C_OUT != 2) {
        fprintf(stderr, "unexpected dims\n"); return 3;
    }
    // expected size: header 32 bytes + params
    long expected = 32
        + (long)K1 * C_IN * C1 * 4
        + (long)C1 * 4
        + (long)K2 * C1 * C2 * 4
        + (long)C2 * 4
        + (long)C2 * C_OUT * 4
        + (long)C_OUT * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 32);
    const float *conv1_w = p; p += K1 * C_IN * C1;
    const float *conv1_b = p; p += C1;
    const float *conv2_w = p; p += K2 * C1 * C2;
    const float *conv2_b = p; p += C2;
    const float *linear_w = p; p += C2 * C_OUT;
    const float *linear_b = p;

    uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf1 = malloc(L * C1 * sizeof(float));
    float *buf2 = malloc(L * C2 * sizeof(float));
    float pool[C2];
    float logits[C_OUT];

    for (long i = 0; i < N; i++) {
        uint32_t k; const uint8_t *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // normalize input to float [-1,1]
        float in[L];
        for (int t = 0; t < L; t++) in[t] = (xi[t] - 127.5f) / 127.5f;

        // conv1: 1->8, kernel 5, pad 2
        for (int c = 0; c < C1; c++) {
            for (int t = 0; t < L; t++) {
                float sum = conv1_b[c];
                for (int kt = 0; kt < K1; kt++) {
                    int idx = t - 2 + kt;
                    if (idx >= 0 && idx < L) {
                        sum += in[idx] * conv1_w[(kt * C_IN + 0) * C1 + c];
                    }
                }
                buf1[t * C1 + c] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // conv2: 8->16, kernel 5, pad 2
        for (int c = 0; c < C2; c++) {
            for (int t = 0; t < L; t++) {
                float sum = conv2_b[c];
                for (int kt = 0; kt < K2; kt++) {
                    int idx = t - 2 + kt;
                    if (idx >= 0 && idx < L) {
                        for (int c_in = 0; c_in < C1; c_in++) {
                            sum += buf1[idx * C1 + c_in] * conv2_w[((kt * C1 + c_in) * C2) + c];
                        }
                    }
                }
                buf2[t * C2 + c] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pool
        for (int c = 0; c < C2; c++) {
            float sum = 0;
            for (int t = 0; t < L; t++) sum += buf2[t * C2 + c];
            pool[c] = sum / L;
        }

        // linear
        for (int c = 0; c < C_OUT; c++) {
            float sum = linear_b[c];
            for (int c_in = 0; c_in < C2; c_in++) sum += pool[c_in] * linear_w[c_in * C_OUT + c];
            logits[c] = sum;
        }

        // argmax
        uint8_t best = 0;
        for (int c = 1; c < C_OUT; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```