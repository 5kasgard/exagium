```hypothesis
Family: label-conv1d – a tiny 1D convolutional network with per-position normalization, 8 filters of size 3, ReLU, global max-pooling, and a 2-class linear head.  
Why: The anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear model cannot capture well; weight-sharing convolutions are ideal for such signals and add only ~1k parameters.  
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5 % the extra complexity is not justified.
```

```python
"""label-conv1d: 1D CNN for anomaly detection on 64-byte windows.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
K = 8          # number of filters
L = 3          # kernel size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 50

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
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position normalization on the whole training set
    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std            # (n, d)

    # Prepare convolution: im2col for valid convolution (output length d-L+1)
    out_len = d - L + 1                  # 62
    # We'll do the im2col on the fly per batch for memory efficiency

    # Initialize weights (float32)
    rng = np.random.default_rng(SEED)
    # Conv weights: (K, L)
    W_conv = (rng.uniform(-1, 1, (K, L)) * math.sqrt(6.0 / L)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # Linear weights: (C, K)
    W_lin = (rng.uniform(-1, 1, (C, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    state = [(np.zeros_like(p, np.float32), np.zeros_like(p, np.float32)) for p in params]

    def forward(batch_x):
        """batch_x: (B, d) float32 normalized. Returns logits (B, C) and cache for backward."""
        B = batch_x.shape[0]
        # Conv + ReLU: (B, out_len, K)
        # im2col: (B, out_len, L)
        col = np.lib.stride_tricks.sliding_window_view(batch_x, L, axis=1)  # (B, out_len, L)
        # (B, out_len, L) @ (L, K) -> (B, out_len, K)
        conv_out = col @ W_conv.T + b_conv      # (B, out_len, K)
        relu_out = np.maximum(conv_out, 0)
        # Global max pooling over time: (B, K)
        pool_out = relu_out.max(axis=1)
        # Linear: (B, C)
        logits = pool_out @ W_lin.T + b_lin
        cache = (batch_x, col, conv_out, relu_out, pool_out)
        return logits, cache

    def loss_and_grad(logits, y_batch, cache):
        B = logits.shape[0]
        # Softmax cross-entropy
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Gradient on logits
        grad_logits = probs.copy()
        grad_logits[np.arange(B), y_batch] -= 1.0
        grad_logits /= B
        # Backward through linear
        _, _, _, _, pool_out = cache
        grad_W_lin = grad_logits.T @ pool_out + L2 * W_lin
        grad_b_lin = grad_logits.sum(axis=0)
        grad_pool = grad_logits @ W_lin
        # Backward through max pooling
        _, _, conv_out, relu_out, _ = cache
        # grad_pool: (B, K) -> need to broadcast to (B, out_len, K) where relu_out was max
        # We'll create a mask of max positions (first max wins)
        max_mask = (relu_out == relu_out.max(axis=1, keepdims=True)).astype(np.float32)
        # In case of multiple max, divide by count to split gradient
        max_count = max_mask.sum(axis=1, keepdims=True)
        max_mask /= max_count
        grad_relu = grad_pool[:, None, :] * max_mask   # (B, out_len, K)
        # Backward through ReLU
        grad_conv = grad_relu * (conv_out > 0).astype(np.float32)
        # Backward through convolution
        batch_x, col, _, _, _ = cache
        # grad_W_conv: (K, L) = sum_B sum_out_len grad_conv[b,t,k] * col[b,t,l]
        # grad_conv: (B, out_len, K), col: (B, out_len, L)
        grad_W_conv = np.einsum('btk,btl->kl', grad_conv, col) + L2 * W_conv
        grad_b_conv = grad_conv.sum(axis=(0,1))
        # grad_input not needed
        return [grad_W_conv.astype(np.float32), grad_b_conv.astype(np.float32),
                grad_W_lin.astype(np.float32), grad_b_lin.astype(np.float32)]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    X_norm32 = X_norm.astype(np.float32)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_norm32[idx]
            y_batch = y[idx]
            logits, cache = forward(x_batch)
            grads = loss_and_grad(logits, y_batch, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Format: magic, d, K, L, then float32 arrays: mean[d], std[d], W_conv[K][L], b_conv[K], W_lin[C][K], b_lin[C]
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<4i", magic, d, K, L)
    arrays = [
        mean.astype(np.float32),
        std.astype(np.float32),
        W_conv.astype(np.float32).flatten(),
        b_conv.astype(np.float32),
        W_lin.astype(np.float32).flatten(),
        b_lin.astype(np.float32)
    ]
    body = b"".join(arr.tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3];
    if (d != 64 || K != 8 || L != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int C = 2;
    long expected = 16L + 4L * (2L*d + K*(L + 3) + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *W_conv = ptr; ptr += K * L;
    const float *b_conv = ptr; ptr += K;
    const float *W_lin = ptr; ptr += C * K;
    const float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc((d - L + 1) * K * sizeof(float));
    float *pool_out = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* normalize */
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }
        /* convolution + ReLU */
        int out_len = d - L + 1;
        for (int f = 0; f < K; f++) {
            const float *w = W_conv + f * L;
            float bias = b_conv[f];
            float max_val = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float sum = bias;
                for (int l = 0; l < L; l++) sum += norm[t + l] * w[l];
                float val = sum > 0 ? sum : 0;
                if (val > max_val) max_val = val;
            }
            pool_out[f] = max_val;
        }
        /* linear */
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < K; f++) sum += pool_out[f] * W_lin[c * K + f];
            logits[c] = sum;
        }
        /* argmax */
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```