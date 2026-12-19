```hypothesis
The anomaly detection task involves temporal patterns (spikes, level shifts, frequency changes) that a per-position linear model cannot capture well. A tiny 1D CNN with 8 filters of kernel size 5, global average pooling, and a linear classifier should learn local temporal features and achieve higher accuracy than label-linear with minimal CPU cost (~2k FLOPs/item). If dev accuracy does not exceed label-linear by at least 0.5%, the family does not justify its complexity.
```

```python
"""Tiny 1D CNN for anomaly detection: 8 filters, kernel 5, ReLU, global average pooling, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Weights format: magic 0x31564E43, int32 F,K,L,C; float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 32
EPOCHS = 30
FILTERS = 8
KERNEL = 5
IN_LEN = 64
OUT_LEN = IN_LEN - KERNEL + 1  # 60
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
    assert card["input"]["bytes"] == IN_LEN
    assert card["classes"] == CLASSES

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, IN_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Convert bytes to original float scale: (byte/255)*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    rng = np.random.default_rng(SEED)

    # Initialize weights
    conv_w = (rng.normal(0, math.sqrt(2.0 / (KERNEL * 1)), (FILTERS, KERNEL))).astype(np.float32)
    conv_b = np.zeros(FILTERS, dtype=np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, CLASSES))).astype(np.float32)
    fc_b = np.zeros(CLASSES, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x_batch):
        # x_batch: (B, IN_LEN)
        B = x_batch.shape[0]
        # Convolution: (B, FILTERS, OUT_LEN)
        conv_out = np.zeros((B, FILTERS, OUT_LEN), dtype=np.float32)
        for f in range(FILTERS):
            for i in range(OUT_LEN):
                conv_out[:, f, i] = np.dot(x_batch[:, i:i+KERNEL], conv_w[f]) + conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global average pooling
        pooled = conv_out.mean(axis=2)  # (B, FILTERS)
        # Linear
        logits = pooled @ fc_w + fc_b  # (B, CLASSES)
        return logits, pooled, conv_out

    def backward(x_batch, y_batch, pooled, conv_out, logits):
        B = x_batch.shape[0]
        # Softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        probs /= B  # (B, CLASSES)

        # fc gradients
        grad_fc_w = pooled.T @ probs + L2 * fc_w  # (FILTERS, CLASSES)
        grad_fc_b = probs.sum(axis=0)             # (CLASSES,)

        # Backprop through pooling
        grad_pooled = probs @ fc_w.T  # (B, FILTERS)
        grad_conv_out = grad_pooled[:, :, None] / OUT_LEN  # (B, FILTERS, OUT_LEN)

        # ReLU gradient
        grad_conv_out[conv_out <= 0] = 0

        # Convolution gradients
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        for f in range(FILTERS):
            for i in range(OUT_LEN):
                grad_conv_w[f] += np.dot(grad_conv_out[:, f, i], x_batch[:, i:i+KERNEL])
                grad_conv_b[f] += grad_conv_out[:, f, i].sum()
        grad_conv_w += L2 * conv_w

        return [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            logits, pooled, conv_out = forward(x_batch)
            grads = backward(x_batch, y_batch, pooled, conv_out, logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x31564E43  # 'CNV1' little-endian
    header = struct.pack("<5i", magic, FILTERS, KERNEL, IN_LEN, CLASSES)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Tiny 1D CNN inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte (class 0 or 1). */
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
    if (nw < 20 || hd[0] != 0x31564E43) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (F <= 0 || K <= 0 || L != 64 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int OUT_LEN = L - K + 1;  // 60
    long expected = 20 + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_f = malloc(L * sizeof(float));
    float *conv_out = malloc(F * OUT_LEN * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // Convert bytes to float: (byte/255)*8 - 4
        for (int j = 0; j < L; j++) x_f[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + (long)f * K;
            float b = conv_b[f];
            for (int t = 0; t < OUT_LEN; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += x_f[t + kk] * w[kk];
                conv_out[(long)f * OUT_LEN + t] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < OUT_LEN; t++) sum += conv_out[(long)f * OUT_LEN + t];
            pooled[f] = sum / OUT_LEN;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[(long)f * C + c];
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