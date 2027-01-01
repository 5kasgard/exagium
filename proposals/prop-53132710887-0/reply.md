```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 3, ReLU, global max-pool, linear) exploits local temporal structure (spikes, level shifts, frequency changes) that per-position linear models miss. The model has ~180 parameters, so it trains fast and infer.c stays tiny. If dev accuracy does not beat label-linear by ≥1 pp, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy+stdlib only.
Architecture: per-position z-score -> Conv1D(8 filters, k=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(2).
Exported weights: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
F = 8          # number of filters
K = 3          # kernel size
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50    # full passes over 4000 samples
PAD = 1        # padding to keep length 64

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
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std   # (n, d)

    # Initialize parameters
    # Conv: (F, K) because input channel = 1
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # Linear: (F, C)
    W_lin = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):   # x: (B, d)
        # Conv1D with padding=1, stride=1 -> (B, d, F)
        B = x.shape[0]
        out = np.zeros((B, d, F), dtype=np.float32)
        for f in range(F):
            for k in range(K):
                pos = k - PAD   # -1, 0, 1
                if pos == -1:
                    out[:, 0, f] += x[:, 0] * W_conv[f, k]   # left pad with first value? Actually we can pad with 0.
                    # Simpler: pad with zeros. Since normalized, zero is mean.
                    out[:, 1:, f] += x[:, :-1] * W_conv[f, k]
                elif pos == 0:
                    out[:, :, f] += x * W_conv[f, k]
                else:  # pos == 1
                    out[:, :-1, f] += x[:, 1:] * W_conv[f, k]
                    out[:, -1, f] += x[:, -1] * W_conv[f, k]
        out += b_conv
        # ReLU
        np.maximum(out, 0, out=out)
        # Global max pool over time -> (B, F)
        pooled = out.max(axis=1)
        # Linear
        logits = pooled @ W_lin + b_lin
        return logits, pooled, out  # return intermediates for backward

    def softmax_grad(logits, y_idx):
        # logits: (B, C), y_idx: (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_idx] -= 1.0
        return probs / B   # (B, C)

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_norm[idx].astype(np.float32)
            y_batch = y[idx]

            logits, pooled, conv_out = forward(x_batch)
            g_logits = softmax_grad(logits, y_batch)   # (B, C)

            # Gradients for linear
            g_W_lin = pooled.T @ g_logits + L2 * W_lin
            g_b_lin = g_logits.sum(axis=0)

            # Backprop through max pool
            g_pooled = g_logits @ W_lin.T   # (B, F)
            g_conv_out = np.zeros_like(conv_out)
            for b in range(conv_out.shape[0]):
                for f in range(F):
                    max_pos = np.argmax(conv_out[b, :, f])
                    g_conv_out[b, max_pos, f] = g_pooled[b, f]

            # Backprop through ReLU
            g_conv_out[conv_out <= 0] = 0

            # Backprop through convolution
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            # For each filter and kernel offset
            for f in range(F):
                for k in range(K):
                    pos = k - PAD
                    if pos == -1:
                        # contribution from x[:, 0] to out[:, 0] and x[:, :-1] to out[:, 1:]
                        g_W_conv[f, k] = np.sum(g_conv_out[:, 0, f] * x_batch[:, 0]) \
                                         + np.sum(g_conv_out[:, 1:, f] * x_batch[:, :-1])
                    elif pos == 0:
                        g_W_conv[f, k] = np.sum(g_conv_out[:, :, f] * x_batch)
                    else:  # pos == 1
                        g_W_conv[f, k] = np.sum(g_conv_out[:, :-1, f] * x_batch[:, 1:]) \
                                         + np.sum(g_conv_out[:, -1, f] * x_batch[:, -1])
                g_b_conv[f] = g_conv_out[:, :, f].sum()
            g_W_conv += L2 * W_conv

            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0 or 1). */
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
    if (d != 64 || K != 3 || C != 2 || F <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    /* Expected float counts: mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C] */
    long nfloats = 2L*d + (long)F*K + F + (long)F*C + C;
    if (nw != 20 + 4*nfloats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Normalize */
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        /* Conv1D with padding=1 (zero padding) -> ReLU */
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int pos_in = t + kk - 1;   // -1, 0, 1
                    float val = 0.0f;
                    if (pos_in >= 0 && pos_in < d) val = x_norm[pos_in];
                    sum += val * W_conv[f * K + kk];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                conv_out[t * F + f] = relu;
                if (relu > max_val) max_val = relu;
            }
            pooled[f] = max_val;
        }

        /* Linear */
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_lin[f * C + c];
            }
            logits[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```