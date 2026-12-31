```hypothesis
Family: tcn1 (tiny 1D temporal convolutional network). The anomaly types (spike, level shift, frequency change) manifest as local or global temporal patterns in the 64-sample quantized sinusoids. A single 1D convolution with 8 filters of kernel 3, ReLU, global max-pooling, and a linear head captures these patterns with ~50 parameters. It should surpass the linear baseline (0.9695) by modeling local interactions, while staying far cheaper than the 0.9880 CNN (51k instructions). If dev accuracy is below 0.975 or inference cost exceeds 10k instructions, the hypothesis fails.
```
```python
"""tcn1: tiny 1D temporal convolutional network for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input (64,) -> normalize to [-1,1] -> Conv1D(8 filters, kernel=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(2) -> logits.
Training: Adam lr=1e-3, L2=1e-4, batch=64, epochs=100 on all 4000 train samples.
Weights file: magic 0x54434E31 ('TCN1'), int32 d=64, H=8, C=2, K=3; then float32 arrays in order:
conv_w[H][K], conv_b[H], lin_w[H][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
H = 8          # number of filters
K = 3          # kernel size
C = 2          # classes
D = 64         # input length (fixed by card)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    assert card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    # Normalize bytes to [-1, 1] (approximate inverse of quantization)
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (N, D)
    Xf = Xf[:, :, None]  # (N, D, 1)

    rng = np.random.default_rng(SEED)
    # Xavier init for conv (fan_in = 1*K)
    scale_conv = math.sqrt(6.0 / (1 * K))
    conv_w = (rng.uniform(-1, 1, (H, K)) * scale_conv).astype(np.float32)  # (H, K)
    conv_b = np.zeros(H, np.float32)
    # Xavier init for linear (fan_in = H)
    scale_lin = math.sqrt(6.0 / H)
    lin_w = (rng.uniform(-1, 1, (H, C)) * scale_lin).astype(np.float32)   # (H, C)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute indices for convolution with padding=1
    # For each output position t in 0..D-1, we need input indices t-1, t, t+1 (clipped)
    # We'll implement as im2col for speed: (N, D, H, K) but we can do loops since small.
    # Instead, we'll write a vectorized forward/backward using numpy.

    def forward(x):  # x: (N, D, 1)
        # Convolution with padding=1 (zero pad)
        # Pad x: (N, D+2, 1)
        xp = np.pad(x, ((0,0),(1,1),(0,0)), mode='constant')
        # Strided view: (N, D, K)
        # Since K=3, we can manually slice
        x0 = xp[:, 0:D, 0]   # (N, D)
        x1 = xp[:, 1:D+1, 0]
        x2 = xp[:, 2:D+2, 0]
        # Stack to (N, D, K)
        xk = np.stack([x0, x1, x2], axis=2)  # (N, D, K)
        # Convolution: for each filter h, sum over k: xk[:,:,k] * conv_w[h,k] + conv_b[h]
        # Result: (N, D, H)
        conv_out = np.einsum('ndk,hk->ndh', xk, conv_w) + conv_b  # (N, D, H)
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pooling over time (axis=1) -> (N, H)
        pooled = np.max(relu_out, axis=1)
        # Linear
        logits = pooled @ lin_w + lin_b  # (N, C)
        return logits, pooled, relu_out, conv_out, xk

    def softmax_cross_entropy_grad(logits, y):
        # logits: (N, C), y: (N,)
        max_logits = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        return probs / N  # (N, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = Xf[idx]
            yb = y[idx]
            Nb = len(idx)

            # Forward
            logits, pooled, relu_out, conv_out, xk = forward(xb)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, yb)  # (Nb, C)

            # Backward linear
            grad_lin_w = pooled.T @ grad_logits + L2 * lin_w  # (H, C)
            grad_lin_b = np.sum(grad_logits, axis=0)          # (C,)
            grad_pooled = grad_logits @ lin_w.T               # (Nb, H)

            # Backward global max pooling
            # grad_relu_out: (Nb, D, H) zero except at max positions
            grad_relu_out = np.zeros_like(relu_out)
            # Find max positions per sample per filter
            # Since we need the exact max positions (first max wins), we can use argmax
            max_pos = np.argmax(conv_out, axis=1)  # (Nb, H)
            for n in range(Nb):
                for h in range(H):
                    grad_relu_out[n, max_pos[n, h], h] = grad_pooled[n, h]

            # Backward ReLU
            grad_conv_out = grad_relu_out * (conv_out > 0)

            # Backward convolution
            # grad_conv_w: (H, K)
            # grad_conv_w[h,k] = sum_{n,t} grad_conv_out[n,t,h] * xk[n,t,k]
            grad_conv_w = np.einsum('nth,ntk->hk', grad_conv_out, xk) + L2 * conv_w
            grad_conv_b = np.sum(grad_conv_out, axis=(0,1))  # (H,)

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # After training, write weights
    # Order: conv_w (H, K), conv_b (H), lin_w (H, C), lin_b (C)
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, D, H, C, K)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* tcn1 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x54434E31, int32 d=64, H=8, C=2, K=3;
 * float32 conv_w[H][K], conv_b[H], lin_w[H][C], lin_b[C]. */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || H != 8 || C != 2 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)H * K + H + (long)H * C + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += H * K;
    const float *conv_b = p; p += H;
    const float *lin_w  = p; p += H * C;
    const float *lin_b  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xpad = malloc((d + 2) * sizeof(float));
    float *conv_out = malloc(d * H * sizeof(float));
    float *pooled = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1] and pad with zeros
        xpad[0] = 0.0f; xpad[d+1] = 0.0f;
        for (int t = 0; t < d; t++) {
            xpad[t+1] = (xi[t] - 127.5f) / 127.5f;
        }

        // Convolution + ReLU, track max per filter
        for (int h = 0; h < H; h++) pooled[h] = -1e30f;
        for (int t = 0; t < d; t++) {
            for (int h = 0; h < H; h++) {
                float sum = conv_b[h];
                for (int kk = 0; kk < K; kk++) {
                    sum += xpad[t + kk] * conv_w[h * K + kk];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > pooled[h]) pooled[h] = relu;
            }
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int h = 0; h < H; h++) {
                sum += pooled[h] * lin_w[h * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xpad); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```