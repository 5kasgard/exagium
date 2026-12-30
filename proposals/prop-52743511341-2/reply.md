```hypothesis
Family: label-cnn1d (1D convolutional network with global max pooling).
Why: The anomaly types (spike, level shift, frequency change) create local or global temporal patterns in the 64-sample windows. A small 1D CNN can learn translation-invariant filters for such patterns, while the per-position linear model cannot capture temporal context. With only 8 filters of kernel size 5, the model has ~200 parameters, ensuring fast CPU inference and low memory.
Failure signal: If dev accuracy does not exceed label-linear (which uses only per-sample statistics) or if inference cost per item exceeds label-linear by more than 2×, the family does not justify its complexity.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only.
Architecture: per-position z-score normalization -> Conv1d(8 filters, kernel=5, padding=2) -> ReLU
-> GlobalMaxPool -> Linear(2) -> softmax. Trained with Adam (lr=3e-3, L2=1e-4) for 50 epochs, batch 64.
Weights exported as float32: magic, d, F, K, C; mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 50
F, K, C = 8, 5, 2  # filters, kernel size, classes
PAD = K // 2
MAGIC = 0x434E4E31  # 'CNN1'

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
    rng = np.random.default_rng(SEED)

    # Per-position normalization
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # Initialize weights
    # Conv: He init for ReLU
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # FC: Xavier init
    fc_w = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):  # x: (batch, d)
        # Conv1d with padding
        batch = x.shape[0]
        # Pad manually
        xp = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')  # (batch, d+2*pad)
        # Convolution: for each filter, slide kernel
        # We'll implement as matrix multiplication for speed
        # Create Toeplitz-like matrix? Since d=64, K=5, we can do loops.
        # Better: use im2col
        col = np.lib.stride_tricks.sliding_window_view(xp, K, axis=1)  # (batch, d, K)
        # col shape (batch, d, K) because padding made length d+2*pad, window gives d positions
        # conv: (batch, d, K) @ (K, F) -> (batch, d, F)
        h = np.einsum('bdk,kf->bdf', col, conv_w) + conv_b  # (batch, d, F)
        h = np.maximum(h, 0)  # ReLU
        # Global max pool over time (axis=1)
        pooled = h.max(axis=1)  # (batch, F)
        # FC
        logits = pooled @ fc_w + fc_b  # (batch, C)
        return logits, h, pooled

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad, probs

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xn[idx].astype(np.float32)
            yb = y[idx]
            logits, h, pooled = forward(xb)
            loss, grad_logits, _ = softmax_cross_entropy(logits, yb)

            # Backprop
            # FC gradients
            grad_fc_w = pooled.T @ grad_logits  # (F, C)
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w.T  # (batch, F)

            # Max pool gradient: route gradient to max positions
            grad_h = np.zeros_like(h)
            # For each filter, find max positions per batch
            # h shape (batch, d, F)
            max_mask = (h == h.max(axis=1, keepdims=True))  # (batch, d, F)
            # There could be multiple max positions; distribute equally
            count = max_mask.sum(axis=1, keepdims=True)
            grad_h[max_mask] = (grad_pooled[:, None, :] / count)[max_mask]

            # ReLU gradient
            grad_h[h <= 0] = 0

            # Conv gradient
            # grad_h: (batch, d, F)
            # col: (batch, d, K)
            # grad_conv_w = sum_batch_d (col[b,t,:] * grad_h[b,t,f]) -> (K, F)
            grad_conv_w = np.einsum('bdk,bdf->kf', col, grad_h)
            grad_conv_b = grad_h.sum(axis=(0,1))

            grads = [grad_conv_w.astype(np.float32), grad_conv_b.astype(np.float32),
                     grad_fc_w.astype(np.float32), grad_fc_b.astype(np.float32)]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)

    # Export weights
    # Order: mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]
    out = struct.pack("<5i", MAGIC, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(0x434E4E31), d, F, K, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]. */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int PAD = K / 2;
    long expected = 20L + (long)(d + d + F*K + F + F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1d with padding (constant zero)
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) sum += xn[idx] * w[kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f]; // t=0
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xn); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```