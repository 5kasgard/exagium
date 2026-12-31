```hypothesis
A tiny 1D CNN (8 filters, kernel 5) with per-position z-scoring captures local anomaly patterns (spikes, level shifts, frequency changes) better than a linear model. The model has only ~200 parameters, so inference is fast. If dev accuracy is not >0.98, the model is too weak for this task.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 50
FILTERS = 8
KERNEL = 5
PADDING = KERNEL // 2  # same padding
L2 = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel, padding):
    # x: (N, L), returns (N, L, kernel)
    N, L = x.shape
    x_pad = np.pad(x, ((0,0),(padding,padding)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, kernel, axis=1)
    return cols  # (N, L, kernel)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N, L = X_bytes.shape
    assert L == 64

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    X_norm = (X - mean) / std  # (N, L)

    # Model parameters
    # Conv: (F, 1, K) -> (F, K)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    # Linear: (F, C)
    W_lin = rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, L)
        col = im2col(Xb, KERNEL, PADDING)  # (B, L, K)
        # Conv: (B, L, K) @ (K, F) -> (B, L, F)
        conv_out = col @ W_conv.T + b_conv  # (B, L, F)
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling: (B, F)
        pool_out = relu_out.mean(axis=1)
        # Linear: (B, F) @ (F, C) -> (B, C)
        logits = pool_out @ W_lin + b_lin
        return logits, pool_out, relu_out, col

    def loss_grad(logits, yb):
        # Softmax cross-entropy gradient
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs / len(yb)  # (B, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_norm[idx], y[idx]
            B = len(yb)

            logits, pool_out, relu_out, col = forward(Xb)
            grad_logits = loss_grad(logits, yb)  # (B, C)

            # Linear grad
            grad_W_lin = pool_out.T @ grad_logits + L2 * W_lin  # (F, C)
            grad_b_lin = grad_logits.sum(axis=0)                 # (C,)
            grad_pool = grad_logits @ W_lin.T                    # (B, F)

            # Pooling grad (average over L)
            grad_relu = grad_pool[:, None, :] / L                # (B, 1, F) -> broadcast to (B, L, F)
            # ReLU grad
            grad_relu *= (relu_out > 0).astype(np.float32)

            # Conv grad
            # col: (B, L, K), grad_relu: (B, L, F)
            # W_conv grad: (F, K) = sum_B,L (grad_relu[:,:,f] * col[:,:,k])
            grad_W_conv = np.einsum('blf,blk->fk', grad_relu, col) + L2 * W_conv
            grad_b_conv = grad_relu.sum(axis=(0,1))

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Magic: 0x434E4E31 ('CNN1' little-endian)
    # Header: magic, L, FILTERS, KERNEL, C
    header = struct.pack("<5i", 0x434E4E31, L, FILTERS, KERNEL, C)
    # Floats: mean[L], std[L], W_conv[F*K], b_conv[F], W_lin[F*C], b_lin[C]
    floats = np.concatenate([
        mean, std,
        W_conv.ravel(), b_conv,
        W_lin.ravel(), b_lin
    ]).astype('<f4')
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(floats.tobytes())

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t*)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int L = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (L != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    int PAD = K/2;
    size_t exp_floats = 2*L + F*K + F + F*C + C;
    if (nw != 20 + 4L*exp_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *fp = (const float*)(wb + 20);
    const float *mean = fp; fp += L;
    const float *std  = fp; fp += L;
    const float *W_conv = fp; fp += F*K;
    const float *b_conv = fp; fp += F;
    const float *W_lin  = fp; fp += F*C;
    const float *b_lin  = fp;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *col = malloc(L * K * sizeof(float));
    float *conv_out = malloc(L * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // Normalize and im2col
        for (int t = 0; t < L; t++) {
            float val = (xi[t] - mean[t]) / std[t];
            for (int kk = 0; kk < K; kk++) {
                int idx = t + kk - PAD;
                col[t*K + kk] = (idx >= 0 && idx < L) ? (xi[idx] - mean[idx]) / std[idx] : 0.0f;
            }
        }

        // Conv + ReLU
        for (int t = 0; t < L; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) sum += col[t*K + kk] * W_conv[f*K + kk];
                conv_out[t*F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < L; t++) sum += conv_out[t*F + f];
            pool[f] = sum / L;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_lin[f*C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```