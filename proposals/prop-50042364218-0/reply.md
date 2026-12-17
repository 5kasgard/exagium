```hypothesis
Family: label-cnn1d (tiny 1D CNN with 8 filters, kernel=3, global average pooling, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear per-byte model cannot capture. A small CNN learns shift-invariant detectors for these patterns with very few parameters (~50) and low inference cost.
Failure signal: If dev accuracy does not exceed label-linear by >1% or inference cost per item exceeds label-linear by >2x, the family is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input (64,) -> norm per position -> Conv1D(1->8, k=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(8->2).
Exported weights: magic, d, C, K, F, mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
VAL_FRACTION = 0.2  # last 20% of train.in for tuning
F = 8               # number of filters
K = 3               # kernel size

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64 and C == 2 and K == 3

    # split off validation set (last 20%)
    n = X_bytes.shape[0]
    val_start = int(n * (1 - VAL_FRACTION))
    X_tr, X_val = X_bytes[:val_start], X_bytes[val_start:]
    y_tr, y_val = y[:val_start], y[val_start:]

    # per-position normalization stats on training split only
    rng = np.random.default_rng(SEED)
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def normalize(X):
        return ((X.astype(np.float32) - mean) / std).reshape(-1, 1, d)  # (N, 1, d)

    Z_tr = normalize(X_tr)
    Z_val = normalize(X_val)

    # He init for conv, Xavier for fc
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Z, training=True):
        N = Z.shape[0]
        # conv1d with padding=1
        # Z: (N, 1, d)
        # conv_w: (F, K)
        # output: (N, F, d)
        pad = K // 2
        Z_pad = np.pad(Z, ((0,0),(0,0),(pad,pad)), mode='constant')
        conv_out = np.zeros((N, F, d), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, f, :] += Z_pad[:, 0, k:k+d] * conv_w[f, k]
        conv_out += conv_b.reshape(1, F, 1)
        relu_out = np.maximum(conv_out, 0)
        # global average pooling
        pooled = relu_out.mean(axis=2)  # (N, F)
        # linear
        logits = pooled @ fc_w + fc_b  # (N, C)
        return logits, pooled, relu_out, conv_out, Z_pad

    def loss_grad(logits, y):
        N = logits.shape[0]
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        probs /= N
        return probs.astype(np.float32)

    best_val_acc = -1
    best_epoch = 0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        # shuffle training data
        order = rng.permutation(len(y_tr))
        for s in range(0, len(y_tr), BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            logits, pooled, relu_out, conv_out, Z_pad = forward(z)
            g = loss_grad(logits, yy)  # (B, C)

            # gradients
            # fc_w: (F, C), fc_b: (C)
            grad_fc_w = pooled.T @ g + L2 * fc_w
            grad_fc_b = g.sum(axis=0)

            # backprop through pooling and ReLU
            g_pooled = g @ fc_w.T  # (B, F)
            g_relu = g_pooled[:, :, None] / d  # (B, F, 1) broadcast over time
            g_relu[relu_out <= 0] = 0.0

            # conv gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = g_relu.sum(axis=(0,2))
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = (g_relu[:, f, :] * Z_pad[:, 0, k:k+d]).sum() + L2 * conv_w[f, k]

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t = epoch * (len(y_tr) // BATCH) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        val_logits, _, _, _, _ = forward(Z_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    # retrain on full training set for best_epoch+1 epochs
    Z_full = normalize(X_bytes)
    # re-initialize
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z_full[idx], y[idx]
            logits, pooled, relu_out, conv_out, Z_pad = forward(z)
            g = loss_grad(logits, yy)

            grad_fc_w = pooled.T @ g + L2 * fc_w
            grad_fc_b = g.sum(axis=0)

            g_pooled = g @ fc_w.T
            g_relu = g_pooled[:, :, None] / d
            g_relu[relu_out <= 0] = 0.0

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = g_relu.sum(axis=(0,2))
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = (g_relu[:, f, :] * Z_pad[:, 0, k:k+d]).sum() + L2 * conv_w[f, k]

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t = epoch * (n // BATCH) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    conv_w, conv_b, fc_w, fc_b = params

    # write weights
    magic = 0x314E4E43  # "CNN1" little-endian
    expected_size = (5 * 4) + (2 * d * 4) + (F * K + F + F * C + C) * 4
    out = struct.pack("<5i", magic, d, C, K, F)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    assert len(out) == expected_size
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1). */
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
    uint8_t *wbytes = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbytes;
    if (nw < 20 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], F = hd[4];
    if (d != 64 || C != 2 || K != 3 || F != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)(2*d + F*K + F + F*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *fc_w   = conv_b + F;
    const float *fc_b   = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *conv_out = malloc(F * d * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding=1
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;
                    float val = (idx >= 0 && idx < d) ? xnorm[idx] : 0.0f;
                    sum += val * conv_w[f * K + kk];
                }
                conv_out[f * d + t] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[f * d + t];
            pooled[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xnorm); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```