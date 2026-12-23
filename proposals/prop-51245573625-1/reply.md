```hypothesis
Family: label-cnn1d – a tiny 1D CNN with 8 filters of width 5, ReLU, global max‑pooling, and a linear output layer.
Why: The anomalies (spike, level shift, frequency change) are local temporal patterns. A small convolutional layer can learn translation‑invariant detectors for these patterns, while max‑pooling aggregates them over the 64‑sample window. The model has only ~194 float32 weights (≈776 B), so inference is fast (≈2400 multiply‑adds per item) and memory‑light.
Failure signal: Dev accuracy not above label‑linear, or instructions/item significantly higher than label‑linear.
```

```python
"""label-cnn1d: 1D CNN with max-pooling for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: per-position z-scoring -> conv1d(F=8, K=5, ReLU) -> global max-pool -> linear(C=2).
Exported weights: magic 0x434E4E31, d, F, K, C; then float32 arrays mean[d], std[d], W_conv[F*K], b_conv[F], W_fc[F*C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen a priori, no tuning split used)
F, K = 8, 5          # 8 filters, kernel width 5
LR, L2 = 1e-3, 1e-4  # Adam learning rate, L2 weight decay
BATCH = 64
EPOCHS = 50
SEED = 1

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

    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Per-position z-scoring (float32)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X.astype(np.float32) - mean) / std).astype(np.float32)  # (n, d)

    # Initialize parameters (He normal for ReLU)
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32))
    b_conv = np.zeros(F, dtype=np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32))
    b_fc = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Precompute sliding window view indices (we'll use stride_tricks each batch)
    from numpy.lib.stride_tricks import sliding_window_view

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X_norm[idx]          # (B, d)
            yb = y[idx]               # (B,)
            B = Xb.shape[0]

            # Forward
            patches = sliding_window_view(Xb, window_shape=K, axis=1)  # (B, L, K), L = d-K+1
            conv_out = np.einsum('blk,fk->blf', patches, W_conv) + b_conv  # (B, L, F)
            relu_out = np.maximum(conv_out, 0)
            max_vals = np.max(relu_out, axis=1)      # (B, F)
            max_pos = np.argmax(relu_out, axis=1)    # (B, F)
            features = max_vals
            logits = features @ W_fc + b_fc           # (B, C)

            # Softmax + cross-entropy gradient
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Gradients for fc layer
            dW_fc = features.T @ dlogits + L2 * W_fc
            db_fc = np.sum(dlogits, axis=0)

            # Backprop to features
            dfeatures = dlogits @ W_fc.T              # (B, F)

            # Backprop through max-pooling
            drelu_out = np.zeros_like(relu_out)
            b_idx = np.arange(B)[:, None].repeat(F, axis=1).flatten()
            f_idx = np.tile(np.arange(F), B)
            pos_idx = max_pos.flatten()
            drelu_out[b_idx, pos_idx, f_idx] = dfeatures.flatten()

            # Backprop through ReLU
            dconv_out = drelu_out * (conv_out > 0)

            # Gradients for conv layer
            db_conv = np.sum(dconv_out, axis=(0, 1))
            dW_conv = np.einsum('blf,blk->fk', dconv_out, patches) + L2 * W_conv

            grads = [dW_conv, db_conv, dW_fc, db_fc]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x434E4E31  # 'CNN1' little-endian
    header = struct.pack("<4i", magic, d, F, K, C)
    # Order: mean[d], std[d], W_conv[F*K], b_conv[F], W_fc[F*C], b_fc[C]
    body = (mean.tobytes() + std.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(0x434E4E31), d, F, K, C; then float32 mean[d], std[d], W_conv[F*K], b_conv[F], W_fc[F*C], b_fc[C]. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = 2L * d + (long)F * K + F + (long)F * C + C;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(wb + 16);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *W_conv = ptr; ptr += (long)F * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_fc = ptr; ptr += (long)F * C;
    const float *b_fc = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *patches = malloc((d - K + 1) * K * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *features = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            patches[j] = (xi[j] - mean[j]) / std[j];  // reuse patches as normalized input
        }

        // Convolution + ReLU
        int L = d - K + 1;
        for (int f = 0; f < F; f++) {
            float bias = b_conv[f];
            const float *Wf = W_conv + f * K;
            for (int p = 0; p < L; p++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    sum += patches[p + kk] * Wf[kk];
                }
                conv_out[p * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max-pooling
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < L; p++) {
                float v = conv_out[p * F + f];
                if (v > maxv) maxv = v;
            }
            features[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) {
                sum += features[f] * W_fc[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```