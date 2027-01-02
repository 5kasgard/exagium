```hypothesis
Family: label-conv1d (small 1D CNN with global max pooling).  
Reason: Anomalies are local temporal patterns (spike, level shift, frequency change). A few 1D filters can learn matched detectors; global max pooling gives translation invariance. Parameter count ~250, so inference is ~5k FLOPs/item – far cheaper than MLP.  
Failure signal: If dev accuracy does not exceed label-linear by ≥1% (absolute), the family is not justified.
```

```python
"""label-conv1d: 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-normalization -> 16 filters, kernel 5, ReLU -> global max pool -> linear 2-class.
Adam lr=1e-3, L2=1e-4, batch=64, epochs=50."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
NUM_FILTERS = 16
KERNEL_SIZE = 5
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50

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

    # Per-position normalization (ordinal features)
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std

    # Convolution output length (valid)
    L = d - KERNEL_SIZE + 1             # 60

    # Initialize weights
    rng = np.random.default_rng(SEED)
    # Filters: [num_filters, kernel_size]
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # Output layer: [num_filters, C]
    W_out = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward_batch(xb):
        """xb: [B, d] normalized. Returns logits [B, C] and cache for backward."""
        B = xb.shape[0]
        # Convolution: [B, L, NUM_FILTERS]
        conv_out = np.zeros((B, L, NUM_FILTERS), np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, :, f] += xb[:, k:k+L] * W_conv[f, k]
        conv_out += b_conv
        relu_out = np.maximum(conv_out, 0)
        # Global max pooling: [B, NUM_FILTERS]
        pooled = relu_out.max(axis=1)
        # Linear
        logits = pooled @ W_out + b_out
        return logits, (xb, conv_out, relu_out, pooled)

    def backward_batch(xb, yb, cache, grad_logits):
        xb, conv_out, relu_out, pooled = cache
        B = xb.shape[0]
        # Gradient w.r.t. output layer
        grad_W_out = pooled.T @ grad_logits + L2 * W_out
        grad_b_out = grad_logits.sum(axis=0)
        # Gradient w.r.t. pooled
        grad_pooled = grad_logits @ W_out.T
        # Gradient through max pooling: pass gradient only to max positions
        grad_relu = np.zeros_like(relu_out)
        for b in range(B):
            for f in range(NUM_FILTERS):
                max_pos = np.argmax(relu_out[b, :, f])
                grad_relu[b, max_pos, f] = grad_pooled[b, f]
        # Gradient through ReLU
        grad_conv = grad_relu * (conv_out > 0)
        # Gradient w.r.t. conv weights and biases
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = grad_conv.sum(axis=(0,1))
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                grad_W_conv[f, k] = np.sum(xb[:, k:k+L] * grad_conv[:, :, f]) + L2 * W_conv[f, k]
        # Gradient w.r.t. input (not needed further)
        return [grad_W_conv, grad_b_conv, grad_W_out, grad_b_out]

    def softmax_cross_entropy_grad(logits, yb):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, cache = forward_batch(xb)
            grad_logits = softmax_cross_entropy_grad(logits, yb)
            grads = backward_batch(xb, yb, cache, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, NUM_FILTERS, KERNEL_SIZE, C
    magic = 0x434F4E56  # "CONV"
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    # mean[64], std[64], W_conv[16*5], b_conv[16], W_out[16*2], b_out[2]
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_out.astype("<f4").tobytes() +
            b_out.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int L = d - K + 1;  // 60
    size_t expected = 20 + (size_t)(d + d + F*K + F + F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *W_conv = ptr; ptr += F * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_out  = ptr; ptr += F * C;
    const float *b_out  = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(L * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bias = b_conv[f];
            for (int l = 0; l < L; l++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) sum += xn[l + kk] * wf[kk];
                conv_out[l * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int l = 1; l < L; l++) {
                float v = conv_out[l * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_out[f * C + c];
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