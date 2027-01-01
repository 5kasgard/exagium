```hypothesis
Family "seqcnn": a tiny 1D CNN (32 filters, kernel 5) on raw normalized bytes, followed by global max‑pooling and a linear layer.  
It preserves temporal order and learns local anomaly shapes (spikes, level shifts, frequency changes) that bag‑of‑words linear models miss.  
If it does not beat label‑linear, either order is irrelevant or the model capacity is too small for this task.
```

```python
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
K = 32          # number of filters
KERNEL = 5      # kernel size (odd)
PAD = KERNEL // 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):
    return (x.astype(np.float32) - 127.5) / 127.5

def softmax_cross_entropy(logits, y):
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad

def conv1d_forward(x, W, b):
    B, C_in, L = x.shape
    K_out, _, K = W.shape
    assert C_in == 1
    x_pad = np.pad(x, ((0,0),(0,0),(PAD,PAD)), mode='constant')
    windows = sliding_window_view(x_pad, K, axis=-1)  # (B, 1, L, K)
    windows_flat = windows.reshape(B, L, K)            # (B, L, K)
    W_flat = W.reshape(K_out, K)                       # (K_out, K)
    out = windows_flat @ W_flat.T + b                  # (B, L, K_out)
    out = out.transpose(0, 2, 1)                       # (B, K_out, L)
    return out, windows_flat

def conv1d_backward(grad_out, windows_flat, W, b, L2):
    B, K_out, L = grad_out.shape
    K = W.shape[1]
    grad_out_t = grad_out.transpose(0, 2, 1)           # (B, L, K_out)
    grad_W = grad_out_t.transpose(0, 2, 1).reshape(-1, K_out).T @ windows_flat.reshape(-1, K)
    grad_W /= B
    grad_W += L2 * W
    grad_b = grad_out.mean(axis=(0,2))
    grad_x_flat = grad_out_t @ W                       # (B, L, K)
    grad_x_pad = np.zeros((B, 1, L + 2*PAD), dtype=np.float32)
    for k in range(K):
        grad_x_pad[:, 0, k:k+L] += grad_x_flat[:, :, k]
    grad_x = grad_x_pad[:, :, PAD:PAD+L]
    return grad_x, grad_W, grad_b

def relu_forward(x):
    mask = (x > 0)
    return x * mask, mask

def relu_backward(grad, mask):
    return grad * mask

def maxpool1d_forward(x):
    max_vals = np.max(x, axis=2)
    argmax = np.argmax(x, axis=2)
    return max_vals, argmax

def maxpool1d_backward(grad, argmax, shape):
    B, K = grad.shape
    _, _, L = shape
    grad_x = np.zeros(shape, dtype=np.float32)
    for b in range(B):
        for k in range(K):
            grad_x[b, k, argmax[b, k]] = grad[b, k]
    return grad_x

def dense_forward(x, W, b):
    return x @ W.T + b

def dense_backward(grad_out, x, W, b, L2):
    B, K = x.shape
    grad_W = grad_out.T @ x / B + L2 * W
    grad_b = grad_out.mean(axis=0)
    grad_x = grad_out @ W
    return grad_x, grad_W, grad_b

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64
    C = card["classes"]
    assert C == 2

    X = normalize(X_bytes)[:, None, :]  # (n, 1, 64)

    rng = np.random.default_rng(SEED)
    W1 = rng.normal(0, math.sqrt(2.0 / (1 * KERNEL)), (K, 1, KERNEL)).astype(np.float32)
    b1 = np.zeros(K, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / K), (C, K)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            y_batch = y[idx]
            B = x.shape[0]

            conv_out, windows = conv1d_forward(x, W1, b1)
            relu_out, relu_mask = relu_forward(conv_out)
            pool_out, pool_argmax = maxpool1d_forward(relu_out)
            logits = dense_forward(pool_out, W2, b2)
            loss, grad_logits = softmax_cross_entropy(logits, y_batch)

            grad_pool, grad_W2, grad_b2 = dense_backward(grad_logits, pool_out, W2, b2, L2)
            grad_relu = maxpool1d_backward(grad_pool, pool_argmax, relu_out.shape)
            grad_conv = relu_backward(grad_relu, relu_mask)
            grad_x, grad_W1, grad_b1 = conv1d_backward(grad_conv, windows, W1, b1, L2)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<iiiii", magic, d, C, K, KERNEL)
    W1_flat = W1.reshape(-1)
    b1_flat = b1
    W2_flat = W2.reshape(-1)
    b2_flat = b2
    out = header + W1_flat.astype("<f4").tobytes() + b1_flat.astype("<f4").tobytes() + W2_flat.astype("<f4").tobytes() + b2_flat.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], KERNEL = hd[4];
    if (C != 2 || d != 64 || K != 32 || KERNEL != 5) {
        fprintf(stderr, "unexpected weight dimensions\n"); return 3;
    }
    long expected = 20 + 4L * (K * KERNEL + K + C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W1 = (const float *)(hd + 5);
    const float *b1 = W1 + K * KERNEL;
    const float *W2 = b1 + K;
    const float *b2 = W2 + C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *pool_out = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    float *input_f = malloc(d * sizeof(float));
    int pad = KERNEL / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            input_f[j] = (xi[j] - 127.5f) / 127.5f;
        }
        for (int f = 0; f < K; f++) {
            const float *w = W1 + f * KERNEL;
            float b = b1[f];
            float max_val = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < KERNEL; kk++) {
                    int idx = t - pad + kk;
                    if (idx >= 0 && idx < d) {
                        sum += input_f[idx] * w[kk];
                    }
                }
                if (sum < 0) sum = 0;
                if (sum > max_val) max_val = sum;
            }
            pool_out[f] = max_val;
        }
        for (int c = 0; c < C; c++) {
            const float *w = W2 + c * K;
            float sum = b2[c];
            for (int f = 0; f < K; f++) {
                sum += pool_out[f] * w[f];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(pool_out);
    free(scores);
    free(input_f);
    if (x) free(x);
    return 0;
}
```