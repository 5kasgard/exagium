```hypothesis
Family: label-conv1d (1D convolution + global pooling).  
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a small 1D CNN can detect better than a linear per‑byte model. A single conv layer (8 filters, kernel 3) with global average pooling and a linear head has ~50 parameters, trains fast, and inference is a few hundred FLOPs per window.  
Failure signal: dev accuracy ≤ label‑linear or instructions/item > 2× label‑linear.
```

```python
"""label-conv1d: 1D convolution (8 filters, kernel 3) + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys
import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
FILTERS = 8
KERNEL = 3
PADDING = 1  # same length

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]          # 64
    C = card["classes"]     # 2
    F = FILTERS
    K = KERNEL

    rng = np.random.default_rng(SEED)

    # Per-position normalization (like label-linear)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std < 1e-8] = 1.0
    X_norm = ((X.astype(np.float32) - mean) / std)[:, :, None]  # (n, d, 1)

    # Initialize parameters
    # conv_weight: (F, K, 1) -> we'll use (F, K)
    scale = math.sqrt(6.0 / (K * 1))
    conv_w = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # linear: (F, C)
    scale2 = math.sqrt(6.0 / F)
    lin_w = (rng.uniform(-1, 1, (F, C)) * scale2).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X_norm.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    total_steps = MAX_EPOCHS * steps_per_epoch

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]          # (b, d, 1)
            yy = y[idx]              # (b,)

            # Forward
            # conv1d with padding=1
            b, d_in, _ = x.shape
            # pad
            x_pad = np.pad(x, ((0,0), (PADDING, PADDING), (0,0)), mode='constant')
            # im2col: (b, d, K)
            col = np.lib.stride_tricks.sliding_window_view(x_pad, (K,1), axis=(1,2)).squeeze(-1)  # (b, d, K)
            # conv: (b, d, F)
            h = np.einsum('bdk,fk->bdf', col, conv_w) + conv_b
            h = np.maximum(h, 0)  # ReLU
            # global average pool over time
            pool = h.mean(axis=1)  # (b, F)
            # linear
            logits = pool @ lin_w + lin_b  # (b, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # Backprop linear
            grad_lin_w = pool.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T  # (b, F)

            # Backprop pool (average)
            grad_h = grad_pool[:, None, :] / d  # (b, 1, F) -> broadcast to (b, d, F)

            # Backprop ReLU
            grad_h[h == 0] = 0

            # Backprop conv
            # grad_conv_w: (F, K) = sum_b sum_d grad_h[b,d,f] * col[b,d,k]
            grad_conv_w = np.einsum('bdf,bdk->fk', grad_h, col) + L2 * conv_w
            grad_conv_b = grad_h.sum(axis=(0,1))

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Format: magic(4), d, C, F, K (5 int32), then float32 arrays:
    # mean[d], std[d], conv_w[F*K], conv_b[F], lin_w[F*C], lin_b[C]
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, C, F, K)
    payload = b""
    payload += mean.astype("<f4").tobytes()
    payload += std.astype("<f4").tobytes()
    payload += conv_w.astype("<f4").tobytes()
    payload += conv_b.astype("<f4").tobytes()
    payload += lin_w.astype("<f4").tobytes()
    payload += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + payload)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0 or 1).
 * Weights format: magic(4), d, C, F, K (int32), then float32:
 * mean[d], std[d], conv_w[F*K], conv_b[F], lin_w[F*C], lin_b[C] */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected weight size: 5*4 + (d + d + F*K + F + F*C + C)*4
    long expected = 20 + (long)(d + d + F*K + F + F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_buf = malloc(d * sizeof(float));
    float *pad_buf = malloc((d + 2) * sizeof(float));  // padding=1 each side
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            in_buf[j] = (xi[j] - mean[j]) / std[j];
        }

        // Pad (constant 0)
        pad_buf[0] = 0.0f;
        memcpy(pad_buf + 1, in_buf, d * sizeof(float));
        pad_buf[d + 1] = 0.0f;

        // Conv1d: F filters, kernel 3, padding 1 -> output length d
        for (int f = 0; f < F; f++) {
            float bias = conv_b[f];
            const float *w = conv_w + f * K;
            for (int t = 0; t < d; t++) {
                float sum = bias;
                sum += pad_buf[t] * w[0];
                sum += pad_buf[t+1] * w[1];
                sum += pad_buf[t+2] * w[2];
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pool over time
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pool[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[f * C + c];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```