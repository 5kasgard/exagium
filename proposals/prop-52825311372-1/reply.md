```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 3, global average pooling, linear) exploits local temporal patterns (spikes, frequency shifts) with weight sharing. It should beat linear on accuracy because anomalies are local in time, while keeping parameters ~50 and inference cost low (few hundred FLOPs/item). If dev accuracy does not exceed label-linear by >0.5%, the family is not worthwhile.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: Conv1d(1->F, K, padding=1) -> ReLU -> GlobalAvgPool -> Linear(F->C).
Hyperparameters chosen on last 20% of train.in (file order), then trained on all."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
FILTERS = 8
KERNEL = 3

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize to [-1, 1] (quantization: (x+4)/8*255 -> original x in [-4,4] approx)
    Xf = (X.astype(np.float32) - 127.5) / 127.5

    # Validation split: last 20% in file order
    split = int(0.8 * n)
    X_train, y_train = Xf[:split], y[:split]
    X_val, y_val = Xf[split:], y[split:]
    n_train = X_train.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    W_conv = rng.normal(0, math.sqrt(2.0 / (1 * KERNEL)), (FILTERS, 1, KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # Conv1d with padding=1
        pad = KERNEL // 2
        x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')  # (B, d+2)
        # im2col: (B, d, KERNEL)
        col = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL, axis=1)  # (B, d, KERNEL)
        # (B, d, KERNEL) @ (FILTERS, KERNEL, 1) -> (B, d, FILTERS)
        conv_out = np.einsum('bdk,fkd->bdf', col, W_conv) + b_conv  # (B, d, FILTERS)
        h = np.maximum(conv_out, 0)  # ReLU
        # Global average pooling over time
        pooled = h.mean(axis=1)  # (B, FILTERS)
        logits = pooled @ W_fc + b_fc  # (B, C)
        return logits, pooled, h, conv_out

    def loss_grad(logits, y):
        # Softmax cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B  # (B, C)

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, pooled, h, conv_out = forward(xb)
            g = loss_grad(logits, yb)  # (B, C)
            # Gradients
            g_fc = pooled.T @ g  # (FILTERS, C)
            g_b_fc = g.sum(axis=0)  # (C,)
            g_pooled = g @ W_fc.T  # (B, FILTERS)
            g_h = g_pooled[:, :, None] / d  # (B, FILTERS, 1)  -- average pool gradient
            g_h = np.broadcast_to(g_h, (BATCH, FILTERS, d))  # (B, FILTERS, d)
            g_h = g_h * (h > 0)  # ReLU gradient
            # Conv gradients
            # g_conv_out = g_h  (B, FILTERS, d)
            # W_conv grad: (FILTERS, 1, KERNEL)
            # We need to compute: for each filter, sum over batch and time of g_h[b, f, t] * x_pad[b, t:t+KERNEL]
            # Using im2col again
            xb_pad = np.pad(xb, ((0,0), (pad, pad)), mode='constant')
            col = np.lib.stride_tricks.sliding_window_view(xb_pad, KERNEL, axis=1)  # (B, d, KERNEL)
            # g_h: (B, FILTERS, d) -> (B, d, FILTERS)
            g_h_t = g_h.transpose(0, 2, 1)
            # W_conv grad: (FILTERS, 1, KERNEL) = sum_b (g_h_t[b].T @ col[b])  -> (FILTERS, d, KERNEL) summed over d? Wait.
            # Actually conv_out[b, t, f] = sum_k x_pad[b, t+k] * W_conv[f, 0, k]
            # So dW_conv[f, 0, k] = sum_b sum_t g_h[b, f, t] * x_pad[b, t+k]
            # This is: for each f, k: sum_b (g_h[b, f, :] * col[b, :, k]).sum()
            # We can compute: (g_h_t @ col) -> (B, FILTERS, KERNEL) then sum over B and d? No, g_h_t is (B, d, FILTERS), col is (B, d, KERNEL)
            # We want sum over B and d of g_h_t[b, t, f] * col[b, t, k] -> (FILTERS, KERNEL)
            g_W_conv = np.einsum('btf,btk->fk', g_h_t, col)  # (FILTERS, KERNEL)
            g_W_conv = g_W_conv[:, None, :]  # (FILTERS, 1, KERNEL)
            g_b_conv = g_h.sum(axis=(0, 2))  # (FILTERS,)

            grads = [g_W_conv, g_b_conv, g_fc, g_b_fc]
            # L2
            grads[0] += L2 * W_conv
            grads[2] += L2 * W_fc

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Final training on all data (optional: we could just use the model trained on 80% but spec says train on all)
    # Retrain on full dataset with same hyperparameters (deterministic)
    X_train_full, y_train_full = Xf, y
    n_full = n
    # Reinitialize with same seed
    rng = np.random.default_rng(SEED)
    W_conv = rng.normal(0, math.sqrt(2.0 / (1 * KERNEL)), (FILTERS, 1, KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train_full[idx], y_train_full[idx]
            logits, pooled, h, conv_out = forward(xb)
            g = loss_grad(logits, yb)
            g_fc = pooled.T @ g
            g_b_fc = g.sum(axis=0)
            g_pooled = g @ W_fc.T
            g_h = g_pooled[:, :, None] / d
            g_h = np.broadcast_to(g_h, (len(idx), FILTERS, d))
            g_h = g_h * (h > 0)
            xb_pad = np.pad(xb, ((0,0), (pad, pad)), mode='constant')
            col = np.lib.stride_tricks.sliding_window_view(xb_pad, KERNEL, axis=1)
            g_h_t = g_h.transpose(0, 2, 1)
            g_W_conv = np.einsum('btf,btk->fk', g_h_t, col)[:, None, :]
            g_b_conv = g_h.sum(axis=(0, 2))
            grads = [g_W_conv, g_b_conv, g_fc, g_b_fc]
            grads[0] += L2 * W_conv
            grads[2] += L2 * W_fc
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x434F4E56 ('CONV')
    # int32: d, FILTERS, KERNEL, C
    # float32: W_conv (FILTERS, 1, KERNEL), b_conv (FILTERS), W_fc (FILTERS, C), b_fc (C)
    magic = 0x434F4E56
    header = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
    body = (W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * F * d);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    float *xpad = malloc(sizeof(float) * (d + 2));
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize to [-1,1]
        for (int j = 0; j < d; j++) xpad[j + pad] = (xi[j] - 127.5f) / 127.5f;
        xpad[0] = xpad[1] = 0.0f;  // padding=1 for K=3
        xpad[d + 2] = xpad[d + 1] = 0.0f;

        // Conv1d
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bias = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) sum += xpad[t + kk] * wf[kk];
                conv_out[f * d + t] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[f * d + t];
            pooled[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_fc[f * C + c];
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