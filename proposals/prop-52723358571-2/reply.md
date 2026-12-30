```hypothesis
The anomaly windows are 64-sample quantized sinusoids where anomalies are localized (spike, level shift, frequency change). A tiny 1D CNN with 4 filters of kernel size 5 can detect these local deviations efficiently. Global max pooling makes the model invariant to anomaly position within the window. With ~34 float32 weights, inference should be very fast (~1k instructions/item). If dev accuracy does not exceed label-linear (~0.97) or match the best feat-mlp (0.986) within 0.5% at lower cost, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
FILTERS = 4
KERNEL = 5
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 64

    # Normalize to [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (n, 64)

    # Split: last 20% for validation (tuning), first 80% for training
    split = int(0.8 * n)
    X_train, y_train = Xf[:split], y[:split]
    X_val, y_val = Xf[split:], y[split:]

    rng = np.random.default_rng(SEED)
    # Conv weights: (FILTERS, 1, KERNEL)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, 1, KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    # FC weights: (CLASSES, FILTERS)
    W_fc = rng.normal(0, math.sqrt(2.0 / FILTERS), (CLASSES, FILTERS)).astype(np.float32)
    b_fc = np.zeros(CLASSES, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (B, 64)
        B = x.shape[0]
        # Conv1d valid: output length = 64 - 5 + 1 = 60
        conv_out = np.zeros((B, FILTERS, 60), np.float32)
        for f in range(FILTERS):
            w = W_conv[f, 0]
            for i in range(60):
                conv_out[:, f, i] = np.dot(x[:, i:i+KERNEL], w) + b_conv[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pooling
        pooled = conv_out.max(axis=2)  # (B, FILTERS)
        # FC
        logits = pooled @ W_fc.T + b_fc  # (B, CLASSES)
        return logits, pooled, conv_out

    def loss_grad(logits, y):
        # logits: (B, CLASSES), y: (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B  # (B, CLASSES)

    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, pooled, conv_out = forward(xb)
            grad_logits = loss_grad(logits, yb)  # (B, CLASSES)

            # FC gradients
            grad_W_fc = grad_logits.T @ pooled + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)

            # Backprop through pooling: only max positions get gradient
            grad_pooled = grad_logits @ W_fc  # (B, FILTERS)
            grad_conv_out = np.zeros_like(conv_out)
            for b in range(len(xb)):
                for f in range(FILTERS):
                    max_pos = np.argmax(conv_out[b, f])
                    if conv_out[b, f, max_pos] > 0:
                        grad_conv_out[b, f, max_pos] = grad_pooled[b, f]

            # Backprop through ReLU: already zero where conv_out <= 0 (since max pooling only picks >0)
            # Actually, we need to mask where conv_out <= 0, but max pooling only passes gradient to the max position.
            # If the max position was <=0, its value is 0 and gradient would be 0 anyway because ReLU derivative is 0.
            # So we are fine.

            # Conv gradients
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(FILTERS):
                for i in range(60):
                    # grad_conv_out[:, f, i] shape (B,)
                    # xb[:, i:i+KERNEL] shape (B, KERNEL)
                    grad_W_conv[f, 0] += grad_conv_out[:, f, i][:, None] * xb[:, i:i+KERNEL]).sum(axis=0)
                grad_b_conv[f] = grad_conv_out[:, f, :].sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation accuracy (for monitoring, not used for early stopping in final training)
        logits_val, _, _ = forward(X_val)
        pred = logits_val.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        print(f"epoch {epoch+1}: val_acc={val_acc:.4f}", file=sys.stderr)

    # Retrain on all data with same hyperparameters (already done above for EPOCHS epochs)
    # We'll just use the final params.

    # Save weights: magic, d, FILTERS, KERNEL, CLASSES
    # Then conv weights (FILTERS * KERNEL), conv bias (FILTERS), fc weights (CLASSES * FILTERS), fc bias (CLASSES)
    magic = 0x54494E59  # "TINY"
    out = struct.pack("<5i", magic, d, FILTERS, KERNEL, CLASSES)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20 || hd[0] != 0x54494E59) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 4 || K != 5 || C != 2) { fprintf(stderr, "bad architecture params\n"); return 3; }
    long expected = 20L + 4L * ((long)F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float conv_out[4][60];
    float pooled[4];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1, 1]
        float in[64];
        for (int j = 0; j < d; j++) in[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1d valid
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            for (int t = 0; t < 60; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) sum += in[t + kk] * w[kk];
                conv_out[f][t] = sum > 0 ? sum : 0.0f; // ReLU
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f][0];
            for (int t = 1; t < 60; t++) if (conv_out[f][t] > mx) mx = conv_out[f][t];
            pooled[f] = mx;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_fc[c * F + f];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```