```hypothesis
Family tinycnn: a tiny 1D CNN (8 filters, kernel 3, ReLU, global max pooling, linear) on normalized bytes.
Exploits local translation-invariant patterns (spikes, level shifts, frequency changes) in sinusoidal windows.
Should beat label-linear (0.9695) by learning temporal features; if dev accuracy ≤0.9695, hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
F = 8
K = 3

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):
    return (x.astype(np.float32) - 127.5) / 127.5

def conv1d_forward(x, W, b):
    N, D = x.shape
    F, K = W.shape
    pad = K // 2
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    out = np.zeros((N, F, D), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            out[:, f, :] += x_pad[:, k:k+D] * W[f, k]
        out[:, f, :] += b[f]
    return out

def relu(x):
    return np.maximum(x, 0)

def max_pool1d(x):
    return np.max(x, axis=2)

def linear_forward(x, W, b):
    return x @ W + b

def softmax_cross_entropy_grad(logits, y):
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def main():
    card = json.load(open(sys.argv[1]))
    D = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]
    X = normalize(X_bytes)
    rng = np.random.default_rng(SEED)
    W_conv = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    b_fc = np.zeros(C, dtype=np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            conv_out = conv1d_forward(x_batch, W_conv, b_conv)
            relu_out = relu(conv_out)
            pool_out = max_pool1d(relu_out)
            logits = linear_forward(pool_out, W_fc, b_fc)
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)
            grad_W_fc = pool_out.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_fc.T
            grad_relu = np.zeros_like(relu_out)
            max_idx = np.argmax(relu_out, axis=2)
            for n in range(grad_pool.shape[0]):
                for f in range(F):
                    grad_relu[n, f, max_idx[n, f]] = grad_pool[n, f]
            grad_conv = grad_relu * (conv_out > 0)
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            x_pad = np.pad(x_batch, ((0,0),(K//2, K//2)), mode='constant')
            for f in range(F):
                for k in range(K):
                    grad_W_conv[f, k] = np.sum(grad_conv[:, f, :] * x_pad[:, k:k+D])
                grad_b_conv[f] = np.sum(grad_conv[:, f, :])
            grad_W_conv += L2 * W_conv
            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    magic = 0x54494E59
    out = struct.pack("<5i", magic, F, K, C, D)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x54494E59) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], K = hd[2], C = hd[3], D = hd[4];
    if (C != 2 || D != 64 || K != 3 || F != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *weights = (const float *)(hd + 5);
    const float *W_conv = weights;
    const float *b_conv = W_conv + F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(F * D * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        float x_norm[D];
        for (int d = 0; d < D; d++) x_norm[d] = (xi[d] - 127.5f) / 127.5f;
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            for (int d = 0; d < D; d++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = d + kk - pad;
                    float val = (idx >= 0 && idx < D) ? x_norm[idx] : 0.0f;
                    sum += val * W_conv[f * K + kk];
                }
                conv_out[f * D + d] = sum;
            }
        }
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int d = 0; d < D; d++) {
                float val = conv_out[f * D + d];
                if (val > 0.0f) val = val; else val = 0.0f;
                if (val > max_val) max_val = val;
            }
            pool_out[f] = max_val;
        }
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_fc[f * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```