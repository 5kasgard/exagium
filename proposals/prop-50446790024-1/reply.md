```hypothesis
Family: label-conv1d. A 1D convolution (8 filters, kernel 5) with global max-pooling and a linear head captures local temporal patterns (spikes, level shifts, frequency changes) that a per-position linear model misses. The model has ~200 parameters, so it trains fast and infer.c runs in ~1k cycles/item. If dev accuracy does not exceed label-linear by >0.5%, the extra non-linearity is not justified for this task.
```
```python
"""label-conv1d: 1D conv + global max-pool + linear for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights: magic, d, F, K, C; float32 mean[d], std[d], conv_w[F*K], conv_b[F], fc_w[F*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
NUM_FILTERS = 8
KERNEL_SIZE = 5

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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (N, d)

    # Model parameters
    F, K = NUM_FILTERS, KERNEL_SIZE
    # He init for conv
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Linear head
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    N = Xn.shape[0]
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx].astype(np.float32)  # (B, d)
            yy = y[idx]
            B = x.shape[0]

            # Forward: conv1d valid -> (B, d-K+1, F)
            # Use sliding window view
            from numpy.lib.stride_tricks import sliding_window_view
            windows = sliding_window_view(x, K, axis=1)  # (B, d-K+1, K)
            conv_out = windows @ conv_w.T + conv_b  # (B, T, F) where T = d-K+1
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.max(axis=1)  # (B, F)
            scores = pooled @ fc_w + fc_b  # (B, C)

            # Softmax cross-entropy gradient
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = probs / B  # (B, C)

            # Backprop
            grad_fc_w = pooled.T @ grad_scores + L2 * fc_w
            grad_fc_b = grad_scores.sum(axis=0)
            grad_pooled = grad_scores @ fc_w.T  # (B, F)

            # Max-pooling gradient: route to max positions
            max_pos = relu_out.argmax(axis=1)  # (B, F)
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(F):
                    grad_relu[b, max_pos[b, f], f] = grad_pooled[b, f]

            # ReLU gradient
            grad_conv = grad_relu * (conv_out > 0)

            # Conv gradient
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0, 1))
            for b in range(B):
                for ti in range(d - K + 1):
                    grad_conv_w += np.outer(grad_conv[b, ti], windows[b, ti])

            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Header: magic, d, F, K, C
    magic = 0x434F4E56  # "CONV"
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d infer: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: 1 byte class (0/1). */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected floats: mean[d], std[d], conv_w[F*K], conv_b[F], fc_w[F*C], fc_b[C]
    long exp_floats = 2L * d + (long)F * K + F + (long)F * C + C;
    if (nw != 20 + 4L * exp_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((d - K + 1) * sizeof(float) * F);
    float *pooled = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < d; j++) {
            float s = std[j];
            xn[j] = s == 0.0f ? 0.0f : ((float)xi[j] - mean[j]) / s;
        }

        // Conv1d valid
        int T = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < T; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += xn[t + kk] * w[kk];
                conv_out[f * T + t] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < T; t++) {
                float v = conv_out[f * T + t];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // Linear head
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f * C + c];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pooled); free(scores);
    return 0;
}
```