```hypothesis
Family: label-tinyconv - a tiny 1D CNN with 16 filters of size 7, ReLU, global max pooling, and a linear head.
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns that linear per-byte models miss.
A small learned convolution detects these patterns anywhere in the 64-sample window; max pooling gives translation invariance.
With only ~160 parameters it trains fast on 4000 samples and runs in ~5k instructions/item.
Failure sign: dev accuracy ≤ 0.97 (beaten by label-linear at 0.9695) or instructions > 20k.
```

```python
"""label-tinyconv: tiny 1D CNN for fixed-size byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input(64) -> Conv1D(16 filters, kernel=7, stride=1, valid) -> ReLU -> GlobalMaxPool -> Linear(2) -> Softmax.
Deterministic (seed 1), Adam, L2, single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
N_FILTERS = 16
KERNEL = 7
POOL_OUT = 58  # 64 - 7 + 1
CLASSES = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize per position to zero mean, unit variance (float32)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X - mu) / sd).astype(np.float32)  # (n, 64)

    rng = np.random.default_rng(SEED)
    # Conv weights: (16, 7), biases: (16,)
    W_conv = (rng.uniform(-1, 1, (N_FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    # Linear: (16, 2), biases: (2,)
    W_lin = (rng.uniform(-1, 1, (N_FILTERS, CLASSES)) * math.sqrt(6.0 / N_FILTERS)).astype(np.float32)
    b_lin = np.zeros(CLASSES, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_cross_entropy_grad(logits, y_idx):
        # logits: (B, 2), y_idx: (B,)
        max_logit = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logit)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)  # (B, 2)

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (B, 64)
            yy = y[idx]              # (B,)
            B = x.shape[0]

            # Forward: Conv1D valid
            # x: (B, 64) -> unfold to (B, 58, 7)
            x_unfold = np.lib.stride_tricks.sliding_window_view(x, KERNEL, axis=1)  # (B, 58, 7)
            # conv_out[b, p, f] = sum_k x_unfold[b, p, k] * W_conv[f, k] + b_conv[f]
            conv_out = np.einsum('bpk,fk->bpf', x_unfold, W_conv) + b_conv  # (B, 58, 16)
            relu_out = np.maximum(conv_out, 0)  # (B, 58, 16)
            # Global max pool over positions
            pooled = relu_out.max(axis=1)       # (B, 16)
            logits = pooled @ W_lin + b_lin     # (B, 2)

            # Backward
            grad_logits = softmax_cross_entropy_grad(logits, yy)  # (B, 2)
            grad_pooled = grad_logits @ W_lin.T                   # (B, 16)
            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin      # (16, 2)
            grad_b_lin = grad_logits.sum(axis=0)                  # (2,)

            # Backprop through max pool: route gradient to max position
            # relu_out: (B, 58, 16), pooled: (B, 16)
            max_pos = relu_out.argmax(axis=1)  # (B, 16)
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(N_FILTERS):
                    grad_relu[b, max_pos[b, f], f] = grad_pooled[b, f]

            # Backprop through ReLU
            grad_conv = grad_relu * (conv_out > 0)  # (B, 58, 16)

            # Backprop through conv: grad_W_conv[f, k] = sum_{b,p} grad_conv[b, p, f] * x_unfold[b, p, k]
            grad_W_conv = np.einsum('bpf,bpk->fk', grad_conv, x_unfold) + L2 * W_conv  # (16, 7)
            grad_b_conv = grad_conv.sum(axis=(0, 1))  # (16,)

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: magic, d=64, H=16, K=7, C=2
    # Order: W_conv[16,7], b_conv[16], W_lin[16,2], b_lin[2], mu[64], sd[64] (for inference normalization)
    magic = 0x54434E31  # 'TCN1' little-endian
    out = struct.pack("<5i", magic, 64, N_FILTERS, KERNEL, CLASSES)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tinyconv inference: ./infer weights.bin in.rec N
 * Weights: magic, d=64, H=16, K=7, C=2; then float32 arrays:
 * W_conv[H][K], b_conv[H], W_lin[H][C], b_lin[C], mu[d], sd[d].
 * Input records: 64 bytes each. Output: one byte class per record. */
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
    int d = hd[1], H = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || H != 16 || K != 7 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)H * K + H + (long)H * C + C + d + d);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *W_conv = p; p += H * K;
    const float *b_conv = p; p += H;
    const float *W_lin = p; p += H * C;
    const float *b_lin = p; p += C;
    const float *mu = p; p += d;
    const float *sd = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const int P = d - K + 1;  // 58

    float *conv_out = malloc(sizeof(float) * P * H);
    float *pooled = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input
        float x_norm[64];
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mu[j]) / sd[j];

        // Conv1D valid + ReLU, track max per filter
        for (int f = 0; f < H; f++) pooled[f] = -INFINITY;
        for (int p_idx = 0; p_idx < P; p_idx++) {
            for (int f = 0; f < H; f++) {
                float sum = b_conv[f];
                const float *w = W_conv + (long)f * K;
                for (int kk = 0; kk < K; kk++) sum += x_norm[p_idx + kk] * w[kk];
                float val = sum > 0.0f ? sum : 0.0f;
                if (val > pooled[f]) pooled[f] = val;
            }
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < H; f++) sum += pooled[f] * W_lin[(long)f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pooled); free(logits);
    return 0;
}
```