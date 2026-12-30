```hypothesis
Family: label-1dcnn (1D convolutional network with global max pooling).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small 1D CNN can capture better than a per-byte linear model. The model has ~180 parameters, so it trains fast and infers with ~2k FLOPs/item.
Failure: If dev accuracy does not exceed label-linear by at least 0.5% (absolute), the added complexity is not justified.
```

```python
"""label-1dcnn: 1D CNN with global max pooling for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=3, pad=1, ReLU) -> GlobalMaxPool -> Dense(2).
Weights: magic 0x31444E43, d, F, K, C; float32 mean[d], std[d], W_conv[F*K], b_conv[F], W_dense[F*C], b_dense[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
FILTERS = 8
KERNEL = 3
PAD = 1  # (KERNEL-1)//2

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    C = card["classes"]
    assert C == 2

    # Per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0) + 1e-6
    Xn = (Xf - mean) / std  # (n, d)

    # Initialize parameters
    W_conv = rng.uniform(-1, 1, (FILTERS, KERNEL)).astype(np.float32) * math.sqrt(2.0 / KERNEL)
    b_conv = np.zeros(FILTERS, np.float32)
    W_dense = rng.uniform(-1, 1, (FILTERS, C)).astype(np.float32) * math.sqrt(2.0 / FILTERS)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute padded input for convolution? We'll do it per batch.
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]  # (b, d)
            yy = y[idx]
            b = x.shape[0]

            # Conv forward: pad=1 -> pad with zeros on both sides
            x_pad = np.pad(x, ((0,0), (PAD, PAD)), mode='constant')  # (b, d+2)
            # Create patches: (b, d, KERNEL)
            patches = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL, axis=1)  # (b, d, KERNEL)
            # Conv: (b, d, KERNEL) @ (FILTERS, KERNEL)^T -> (b, d, FILTERS)
            conv_out = np.einsum('bdk,fk->bdf', patches, W_conv) + b_conv  # (b, d, F)
            relu_out = np.maximum(conv_out, 0)

            # Global max pool over time (axis=1)
            pool_out = relu_out.max(axis=1)  # (b, F)

            # Dense forward
            logits = pool_out @ W_dense + b_dense  # (b, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # Dense gradients
            grad_W_dense = pool_out.T @ grad_logits + L2 * W_dense  # (F, C)
            grad_b_dense = grad_logits.sum(axis=0)  # (C,)

            # Backprop through max pool: route gradient to max positions
            grad_pool = grad_logits @ W_dense.T  # (b, F)
            # Find max indices per sample per filter
            max_idx = relu_out.argmax(axis=1)  # (b, F)
            grad_relu = np.zeros_like(relu_out)
            for i in range(b):
                for f in range(FILTERS):
                    grad_relu[i, max_idx[i, f], f] = grad_pool[i, f]

            # Backprop through ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Conv gradients
            # grad_W_conv: (F, KERNEL) = sum_b sum_d grad_conv[b,d,f] * patches[b,d,k]
            grad_W_conv = np.einsum('bdf,bdk->fk', grad_conv, patches) + L2 * W_conv
            grad_b_conv = grad_conv.sum(axis=(0,1))  # (F,)

            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x31444E43  # "1DNC"
    header = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_dense.astype("<f4").tobytes() +
            b_dense.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-1dcnn inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (argmax). */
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
    if (nw < 20 || hd[0] != 0x31444E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D with padding=1 (zero pad)
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int j = 0; j < d; j++) {
                float sum = bf;
                // kernel indices: j-1, j, j+1
                if (j > 0) sum += xn[j-1] * wf[0];
                sum += xn[j] * wf[1];
                if (j+1 < d) sum += xn[j+1] * wf[2];
                // ReLU
                conv_out[j * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f]; // j=0
            for (int j = 1; j < d; j++) {
                float v = conv_out[j * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * W_dense[f * C + c];
            }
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