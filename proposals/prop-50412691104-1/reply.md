```hypothesis
Family: label-conv1d – a tiny 1D convolutional network (kernel 3, 8 filters, ReLU, global average pooling, linear output).
Why: Anomalies are local temporal perturbations (spike, level shift, frequency change) that a linear per-byte model cannot capture; a small convolution exploits locality and translation invariance.
Failure: If dev accuracy does not exceed label-linear, or if inference cost (instructions/item) is higher.
```

```python
"""label-conv1d: 1D conv (kernel=3, 8 filters) + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 20
CONV_FILTERS = 8
KERNEL_SIZE = 3
L2 = 1e-5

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Normalization per feature
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X - mean) / std).astype(np.float32)   # (n, d)

    # Parameters
    # conv_weight: (filters, kernel_size)
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (CONV_FILTERS, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(CONV_FILTERS, np.float32)
    # dense: (filters, C)
    dense_w = (rng.normal(0, math.sqrt(2.0 / CONV_FILTERS), (CONV_FILTERS, C))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(xb):
        # xb: (batch, d)
        batch = xb.shape[0]
        # conv1d with padding=1 (same length)
        # output: (batch, d, filters)
        out = np.zeros((batch, d, CONV_FILTERS), np.float32)
        for f in range(CONV_FILTERS):
            for k in range(KERNEL_SIZE):
                idx = k - 1  # -1, 0, 1
                if idx == -1:
                    # pad left with 0
                    out[1:, :, f] += xb[:-1, :, None] * conv_w[f, k]
                elif idx == 1:
                    out[:-1, :, f] += xb[1:, :, None] * conv_w[f, k]
                else:
                    out[:, :, f] += xb * conv_w[f, k]
            out[:, :, f] += conv_b[f]
        # ReLU
        np.maximum(out, 0, out=out)
        # global average pool over time
        pooled = out.mean(axis=1)   # (batch, filters)
        # dense
        logits = pooled @ dense_w + dense_b
        return logits, pooled, out

    def backward(xb, yy, logits, pooled, conv_out):
        batch = xb.shape[0]
        # softmax gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(batch), yy] -= 1.0
        probs /= batch

        # dense grad
        grad_dense_w = pooled.T @ probs + L2 * dense_w
        grad_dense_b = probs.sum(axis=0)
        # backprop to pooled
        grad_pooled = probs @ dense_w.T

        # backprop through global avg pool
        grad_conv_out = grad_pooled[:, None, :] / d   # (batch, 1, filters) broadcast

        # ReLU grad
        grad_conv_out[conv_out == 0] = 0

        # conv grad
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        for f in range(CONV_FILTERS):
            for k in range(KERNEL_SIZE):
                idx = k - 1
                if idx == -1:
                    grad_conv_w[f, k] = (xb[:-1].T @ grad_conv_out[1:, :, f]).sum()
                elif idx == 1:
                    grad_conv_w[f, k] = (xb[1:].T @ grad_conv_out[:-1, :, f]).sum()
                else:
                    grad_conv_w[f, k] = (xb.T @ grad_conv_out[:, :, f]).sum()
            grad_conv_b[f] = grad_conv_out[:, :, f].sum()
        grad_conv_w += L2 * conv_w

        return [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yy = Xn[idx], y[idx]
            logits, pooled, conv_out = forward(xb)
            grads = backward(xb, yy, logits, pooled, conv_out)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    # Magic: 0x414E4F4D ('MONA' little-endian? Actually 0x4D4F4E41 is 'ANOM' in LE, but we use integer 0x414E4F4D)
    magic = 0x414E4F4D
    header = struct.pack("<5i", magic, d, CONV_FILTERS, KERNEL_SIZE, C)
    # Floats: mean[d], std[d], conv_w[filters, kernel], conv_b[filters], dense_w[filters, C], dense_b[C]
    flat = np.concatenate([
        mean, std,
        conv_w.ravel(), conv_b,
        dense_w.ravel(), dense_b
    ]).astype("<f4")
    open(sys.argv[4], "wb").write(header + flat.tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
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
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected_floats = 2L * d + F * K + F + F * C + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *fp = (const float *)(hd + 5);
    const float *mean = fp; fp += d;
    const float *std = fp; fp += d;
    const float *conv_w = fp; fp += F * K;
    const float *conv_b = fp; fp += F;
    const float *dense_w = fp; fp += F * C;
    const float *dense_b = fp;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding=1 (same length)
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float acc = b;
                // k=0 -> idx j-1
                if (j > 0) acc += xn[j - 1] * w[0];
                // k=1 -> idx j
                acc += xn[j] * w[1];
                // k=2 -> idx j+1
                if (j + 1 < d) acc += xn[j + 1] * w[2];
                // ReLU
                conv_out[j * F + f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pooled[f] = sum / d;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float acc = dense_b[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * dense_w[f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```