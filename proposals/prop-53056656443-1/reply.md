```hypothesis
Family: label-cnn1d (1D convolutional net for fixed-length byte sequences).
Why: The anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per-byte model cannot capture. A tiny 1D CNN (8 filters, kernel 5, global average pooling, linear head) learns translation-invariant detectors for these patterns with ~200 parameters. Inference is ~3k FLOPs/item, far below the linear baseline's cost if the baseline used a hidden layer, and comparable to label-linear (which is logistic regression). The model is fully deterministic, single-threaded, and exports to a compact weights.bin.
Failure signal: Dev accuracy does not exceed label-linear by at least 1% (absolute) or inference cost per item exceeds 2x label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte-label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score -> Conv1d(F=8, K=5, padding=same) -> ReLU -> GlobalAvgPool -> Linear(C=2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=50. Hyperparameters fixed (no tuning split search)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
F = 8          # number of filters
K = 5          # kernel size
PAD = K // 2   # same padding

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
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position normalization (float64 for stability)
    mu = X_bytes.mean(axis=0).astype(np.float64)
    sd = X_bytes.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    X = ((X_bytes - mu) / sd).astype(np.float32)   # (n, d)

    rng = np.random.default_rng(SEED)

    # He initialization for conv weights
    scale = math.sqrt(2.0 / K)
    W_conv = (rng.normal(0, scale, (F, K)).astype(np.float32))
    b_conv = np.zeros(F, dtype=np.float32)
    # FC layer
    W_fc = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    b_fc = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute indices for same convolution
    # For each output position i (0..d-1), kernel covers i-PAD .. i+PAD
    # We'll implement as im2col for simplicity (d=64, K=5, F=8 small)
    # But we can do direct loops in Python; for speed we vectorize over batch and filters.
    # Since n=4000, batch=64, epochs=50, it's fine.

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # --- Forward ---
            # Conv: (B, d) -> (B, F, d) with same padding
            # We'll pad x with zeros on both sides
            x_pad = np.pad(x, ((0,0), (PAD, PAD)), mode='constant')  # (B, d+2*pad)
            # im2col: (B, d, K)
            col = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (B, d, K)
            # conv: (B, d, K) @ (F, K)^T -> (B, d, F) -> transpose to (B, F, d)
            conv_out = np.einsum('bdk,fk->bfd', col, W_conv) + b_conv.reshape(1, F, 1)
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling over d
            pool_out = relu_out.mean(axis=2)   # (B, F)
            # FC
            logits = pool_out @ W_fc + b_fc    # (B, C)

            # Softmax cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            grad_logits = probs.copy()
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B

            # --- Backward ---
            # FC grads
            grad_W_fc = pool_out.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_fc.T   # (B, F)

            # Pooling grad: divide by d
            grad_relu = grad_pool[:, :, None] / d   # (B, F, 1) -> broadcast to (B, F, d)
            # ReLU grad
            grad_conv = grad_relu * (conv_out > 0)

            # Conv grads
            # grad_W_conv: (F, K) = sum over B,d of grad_conv[:, f, i] * col[b, i, :]
            grad_W_conv = np.einsum('bfd,bdk->fk', grad_conv, col) + L2 * W_conv
            grad_b_conv = grad_conv.sum(axis=(0, 2))

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # --- Export weights.bin ---
    # Magic: 'CNN1' little-endian = 0x314E4E43
    magic = 0x314E4E43
    # All floats as float32 little-endian
    out = struct.pack("<iiii", magic, d, F, K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic (0x314E4E43), d, F, K
 *   float32 mu[d], sd[d]
 *   float32 W_conv[F][K], b_conv[F]
 *   float32 W_fc[F][2], b_fc[2]
 * All floats IEEE-754. No dependencies beyond libc/libm. */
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3];
    if (d != 64 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int C = 2;
    int PAD = K / 2;
    size_t expected = 16
        + (size_t)d * 4 * 2          // mu, sd
        + (size_t)F * K * 4          // W_conv
        + (size_t)F * 4              // b_conv
        + (size_t)F * C * 4          // W_fc
        + (size_t)C * 4;             // b_fc
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *mu = p; p += d;
    const float *sd = p; p += d;
    const float *W_conv = p; p += F * K;
    const float *b_conv = p; p += F;
    const float *W_fc = p; p += F * C;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *x_norm = (float *)malloc(d * sizeof(float));
    float *conv_out = (float *)malloc(F * d * sizeof(float));
    float *pool_out = (float *)malloc(F * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mu[j]) / sd[j];
        }

        // Conv1d same padding (zero pad)
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int j = 0; j < d; j++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j - PAD + kk;
                    if (idx >= 0 && idx < d) sum += x_norm[idx] * wf[kk];
                }
                // ReLU
                conv_out[f * d + j] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[f * d + j];
            pool_out[f] = sum / d;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_fc[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    free(wb);
    return 0;
}
```