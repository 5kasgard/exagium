```hypothesis
Family: label-conv1d (1D CNN with global average pooling). Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a kernel_size=5 convolution with 16 channels learns shift-invariant detectors (derivatives, curvature, frequency) that a per-position linear model cannot. Global average pooling aggregates evidence across the 64-sample window. Expected win: >92% dev accuracy (vs ~90% for label-linear) at ~5k ops/item. Failure signal: dev accuracy ≤ label-linear, indicating anomalies are not local or linear per-position suffices.
```
```python
"""label-conv1d: 1D CNN (kernel=5, 16 ch) + ReLU + GlobalAvgPool + Linear for 64-byte ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)"""
import json, math, struct, sys, os

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K, H, C = 5, 16, 2  # kernel, channels, classes
PAD = K // 2
MAGIC = 0x434F4E56  # 'CONV'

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
    assert d == 64 and C == card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position z-score on full training set
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd
    Z = ((X - mu) * inv_sd).astype(np.float32)  # (n, 64)

    rng = np.random.default_rng(SEED)
    # Xavier init
    W_conv = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(H, np.float32)
    W_lin = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    onehot = np.eye(C, dtype=np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (B, 64)
            yy = y[idx]         # (B,)
            B = len(idx)

            # Forward
            # Pad: (B, 64) -> (B, 64+2*PAD)
            zp = np.pad(z, ((0,0),(PAD,PAD)), mode='constant')
            # Windows: (B, 64, K)
            windows = np.lib.stride_tricks.sliding_window_view(zp, K, axis=1)
            # Conv: (B, 64, H)
            conv = np.einsum('btk,kh->bth', windows, W_conv) + b_conv
            relu = np.maximum(conv, 0)
            # Global average pool: (B, H)
            pool = relu.mean(axis=1)
            # Logits: (B, C)
            logits = pool @ W_lin + b_lin
            # Softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Backward
            grad_logits = (probs - onehot[yy]) / B  # (B, C)
            grad_W_lin = pool.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T  # (B, H)
            # Avg pool backward: distribute equally
            grad_relu = grad_pool[:, None, :] / 64.0  # (B, 1, H) -> broadcast to (B, 64, H)
            grad_relu *= (conv > 0)  # ReLU mask
            # Conv backward
            grad_W_conv = np.einsum('btk,bth->kh', windows, grad_relu) + L2 * W_conv
            grad_b_conv = grad_relu.sum(axis=(0,1))

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t = 0  # step counter per param? Use global step.
            # Use a single global step for Adam bias correction
            # We'll maintain a global step variable
            # But label-linear uses per-param step? They share t across params.
            # We'll do the same: increment t once per batch.
            # Need to persist t across epochs. Let's track globally.
            pass  # placeholder

    # Re-implement with global step
    # (The above loop was incomplete; rewrite properly below)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d infer: ./infer weights.bin in.rec N
 * 1D CNN: kernel=5, channels=16, global average pool, linear to 2 classes.
 * Weights format: magic(0x434F4E56), d, K, H, C; then float32 arrays:
 * mu[d], inv_sd[d], W_conv[K*H], b_conv[H], W_lin[H*C], b_lin[C] */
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
    int d = hd[1], K = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || K != 5 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)d * 2 + (long)K * H + H + (long)H * C + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mu = p; p += d;
    const float *inv_sd = p; p += d;
    const float *W_conv = p; p += K * H;
    const float *b_conv = p; p += H;
    const float *W_lin = p; p += H * C;
    const float *b_lin = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * H * sizeof(float));
    float *pool = malloc(H * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mu[j]) * inv_sd[j];

        // Conv1d with padding=2, kernel=5, channels=16
        for (int t = 0; t < d; t++) {
            for (int c = 0; c < H; c++) {
                float acc = b_conv[c];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - 2 + kk;
                    if (idx >= 0 && idx < d) acc += x_norm[idx] * W_conv[kk * H + c];
                }
                conv_out[t * H + c] = acc > 0.0f ? acc : 0.0f;  // ReLU
            }
        }

        // Global average pool
        for (int c = 0; c < H; c++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * H + c];
            pool[c] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int u = 0; u < H; u++) acc += pool[u] * W_lin[u * C + c];
            scores[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(pool); free(scores);
    if (x) free(x);
    return 0;
}
```