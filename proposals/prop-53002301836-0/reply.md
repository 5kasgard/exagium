```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear)
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in 64-step sinusoids. A small 1D CNN with shared weights captures translation-invariant features better than per-position linear weights, while staying extremely fast (≈3k multiply-adds per item). Global max pooling summarizes the most salient anomaly response.
Failure signal: Dev accuracy ≤ label-linear (≈0.90) or inference cost > 2× label-linear.
```

```python
"""label-conv1d: 1D CNN (8 filters, kernel 5, pad 2) + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
FILTERS = 8
KERNEL = 5
PAD = 2
LR = 1e-3
L2 = 1e-4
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

def im2col(x, kernel, pad):  # x: (n, d) -> (n, d, kernel)
    n, d = x.shape
    xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, kernel, axis=1)  # (n, d, kernel)
    return cols.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64

    # Global normalization (float32)
    X = X_bytes.astype(np.float32)
    mean = X.mean()
    std = X.std() or 1.0
    X = (X - mean) / std

    # Train/validation split (last 20% for tuning)
    val_size = n // 5
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    tr_idx, val_idx = idx[val_size:], idx[:val_size]
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # Initialize weights
    rng = np.random.default_rng(SEED)
    W_conv = (rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL)).astype(np.float32))
    b_conv = np.zeros(FILTERS, np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, 2)).astype(np.float32))
    b_fc = np.zeros(2, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (b, d)
        col = im2col(Xb, KERNEL, PAD)          # (b, d, KERNEL)
        conv = np.einsum('bdk,fk->bfd', col, W_conv) + b_conv  # (b, FILTERS, d)
        relu = np.maximum(conv, 0)
        pool = relu.max(axis=2)                # (b, FILTERS)
        logits = pool @ W_fc + b_fc            # (b, 2)
        return logits, pool, relu, col

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs / len(yb)

    def validate():
        logits, _, _, _ = forward(X_val)
        pred = logits.argmax(1)
        return (pred == y_val).mean()

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx_b = order[s:s+BATCH]
            Xb, yb = X_tr[idx_b], y_tr[idx_b]
            logits, pool, relu, col = forward(Xb)
            g = loss_grad(logits, yb)                    # (b, 2)
            # fc grads
            g_W_fc = pool.T @ g + L2 * W_fc
            g_b_fc = g.sum(0)
            # pool grad
            g_pool = g @ W_fc.T                          # (b, FILTERS)
            # relu grad
            g_relu = np.zeros_like(relu)
            # max pool backprop: route gradient to max positions
            max_pos = relu.argmax(axis=2)                # (b, FILTERS)
            for b in range(len(yb)):
                for f in range(FILTERS):
                    g_relu[b, f, max_pos[b, f]] = g_pool[b, f]
            # conv grads
            g_conv = g_relu * (relu > 0)                 # (b, FILTERS, d)
            g_W_conv = np.einsum('bfd,bdk->fk', g_conv, col) + L2 * W_conv
            g_b_conv = g_conv.sum(axis=(0,2))
            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Retrain on full data with same hyperparameters (few epochs)
    X_all, y_all = X, y
    for epoch in range(5):
        order = rng.permutation(len(X_all))
        for s in range(0, len(X_all), BATCH):
            idx_b = order[s:s+BATCH]
            Xb, yb = X_all[idx_b], y_all[idx_b]
            logits, pool, relu, col = forward(Xb)
            g = loss_grad(logits, yb)
            g_W_fc = pool.T @ g + L2 * W_fc
            g_b_fc = g.sum(0)
            g_pool = g @ W_fc.T
            g_relu = np.zeros_like(relu)
            max_pos = relu.argmax(axis=2)
            for b in range(len(yb)):
                for f in range(FILTERS):
                    g_relu[b, f, max_pos[b, f]] = g_pool[b, f]
            g_conv = g_relu * (relu > 0)
            g_W_conv = np.einsum('bfd,bdk->fk', g_conv, col) + L2 * W_conv
            g_b_conv = g_conv.sum(axis=(0,2))
            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights: magic, d, FILTERS, KERNEL, PAD, C; then mean, std; then params
    C = 2
    magic = 0x434E5631  # "CNV1"
    header = struct.pack("<6i", magic, d, FILTERS, KERNEL, PAD, C)
    body = struct.pack("<2f", mean, std)
    for p in params:
        body += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], PAD = hd[4], C = hd[5];
    if (d != 64 || C != 2 || F <= 0 || K != 5 || PAD != 2) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 24 + 8 + (long)F * K * 4 + F * 4 + (long)F * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 6);
    float mean = ptr[0], std = ptr[1]; ptr += 2;
    const float *W_conv = ptr; ptr += (long)F * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_fc = ptr; ptr += (long)F * C;
    const float *b_fc = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *conv_out = malloc((long)F * d * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - mean) / std;

        // conv1d with padding=2, kernel=5, stride=1
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) sum += in_f[idx] * wf[kk];
                }
                conv_out[f * d + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f * d];
            for (int t = 1; t < d; t++) {
                float v = conv_out[f * d + t];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_fc[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```