```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 5, ReLU, global max-pool, linear) shares weights across time to detect local temporal anomalies (spikes, level shifts, frequency changes) that per-position linear models miss. With ~66 parameters it should beat label-linear accuracy at similar CPU cost. If dev accuracy does not exceed label-linear by ≥1% absolute, the inductive bias is insufficient.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy+stdlib only.
Architecture: input 64 bytes -> normalize to [-1,1] -> Conv1d(8 filters, kernel=5, stride=1, padding=2) -> ReLU
-> GlobalMaxPool over 64 positions -> Linear(8->2) -> softmax.
Exported weights: magic 0x434F4E56, d, C, K, F; then float32 arrays conv_w[F,K], conv_b[F], fc_w[F,C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 80
F = 8          # number of filters
K = 5          # kernel size
PAD = K // 2   # same padding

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
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5  # (n, d)

    rng = np.random.default_rng(SEED)

    # He initialization for conv weights
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), size=(F, K))).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), size=(F, C))).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x_batch):  # x_batch: (b, d)
        b = x_batch.shape[0]
        # Conv1d with same padding (zero pad)
        pad_x = np.pad(x_batch, ((0,0),(PAD,PAD)), mode='constant')  # (b, d+2*pad)
        conv_out = np.zeros((b, d, F), dtype=np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += pad_x[:, k:k+d] * conv_w[f, k]
        conv_out += conv_b
        relu_out = np.maximum(conv_out, 0)  # (b, d, F)
        # Global max pool over time
        pooled = relu_out.max(axis=1)  # (b, F)
        logits = pooled @ fc_w + fc_b  # (b, C)
        return logits, pooled, relu_out, pad_x

    def softmax_grad(logits, y_idx):
        # logits (b, C), y_idx (b,)
        b = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_idx] -= 1.0
        return probs / b  # (b, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, relu_out, pad_x = forward(xb)
            grad_logits = softmax_grad(logits, yb)  # (b, C)

            # Gradients for fc
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w  # (F, C)
            grad_fc_b = grad_logits.sum(axis=0)             # (C,)

            # Backprop through max pool: only max positions get gradient
            grad_pooled = grad_logits @ fc_w.T  # (b, F)
            grad_relu = np.zeros_like(relu_out)  # (b, d, F)
            for f in range(F):
                max_pos = relu_out[:, :, f].argmax(axis=1)  # (b,)
                grad_relu[np.arange(len(idx)), max_pos, f] = grad_pooled[:, f]

            # Backprop through ReLU
            grad_conv = grad_relu * (conv_out > 0)  # (b, d, F)

            # Gradients for conv weights and bias
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0,1))  # (F,)
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = (pad_x[:, k:k+d] * grad_conv[:, :, f]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, C, K, F)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0 or 1).
 * Weights format: magic 0x434F4E56, int32 d, C, K, F; then float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], F = hd[4];
    if (d != 64 || C != 2 || K != 5 || F != 8) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += F * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pad_x = malloc((d + 2 * (K/2)) * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and pad
        int pad = K / 2;
        for (int j = 0; j < pad; j++) pad_x[j] = 0.0f;
        for (int j = 0; j < d; j++) pad_x[pad + j] = (xi[j] - 127.5f) / 127.5f;
        for (int j = 0; j < pad; j++) pad_x[d + pad + j] = 0.0f;

        // Conv1d + ReLU
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += pad_x[t + kk] * conv_w[f * K + kk];
                }
                float relu = sum > 0 ? sum : 0;
                conv_out[t * F + f] = relu;
                if (relu > max_val) max_val = relu;
            }
            pooled[f] = max_val;
        }

        // Linear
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
    return 0;
}
```