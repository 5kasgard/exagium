```hypothesis
Family: label-cnn1d – a tiny 1D CNN (16 filters, kernel 5, global average pooling, linear head).
Why: Anomalies (spikes, level shifts, frequency changes) are local or global temporal patterns; weight-sharing across 64 positions gives translation invariance and better sample efficiency than per-position linear models.
Failure signal: Dev accuracy does not beat label-linear by ≥0.5 pp, or CPU cost per item exceeds label-linear by >20 %.
```

```python
"""label-cnn1d: 1D convolutional net for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-scoring → Conv1D(16 filters, kernel=5, padding='same', ReLU)
→ GlobalAvgPool → Linear(2) → Softmax. Adam lr=3e-3, L2=1e-4, batch=64, epochs≤100.
Weights format (little-endian):
  magic(0x434E4E31), d, nf, ks, C  (int32 each)
  mean[d], std[d] (float32)
  conv_W[nf*ks], conv_b[nf] (float32)
  lin_W[nf*C], lin_b[C] (float32)
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
N_FILTERS = 16
KERNEL_SIZE = 5
PAD = KERNEL_SIZE // 2  # =2 for kernel 5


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
    types = card["input"]["types"]
    C = card["classes"]
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Per-position z-scoring (all types are ordinal per card)
    rng = np.random.default_rng(SEED)
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mean) / std).reshape(n, d, 1)  # (n, d, 1)

    # Initialize parameters
    # Conv: (nf, ks)
    conv_W = (rng.uniform(-1, 1, (N_FILTERS, KERNEL_SIZE)) *
              math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    # Linear: (nf, C)
    lin_W = (rng.uniform(-1, 1, (N_FILTERS, C)) *
             math.sqrt(6.0 / N_FILTERS)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, lin_W, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (batch, d, 1)
        b, d_, _ = x.shape
        # Conv1D with padding='same'
        # Simple loop implementation (fast enough for small sizes)
        conv_out = np.zeros((b, d_, N_FILTERS), np.float32)
        for f in range(N_FILTERS):
            w = conv_W[f]
            for t in range(d_):
                # kernel indices: t - PAD .. t + PAD
                s = 0.0
                for k in range(KERNEL_SIZE):
                    idx = t - PAD + k
                    if 0 <= idx < d_:
                        s += x[t, idx, 0] * w[k]  # x is (b, d, 1) but we need batch dim
                # Actually x is (b, d, 1), so we need to loop over batch too.
        # Let's rewrite with vectorized operations for speed.
        # Use im2col via stride tricks? Simpler: loop over batch and filters, but vectorize over time.
        # Given small sizes, we can do:
        conv_out = np.zeros((b, d_, N_FILTERS), np.float32)
        for f in range(N_FILTERS):
            w = conv_W[f]
            for k in range(KERNEL_SIZE):
                idx = k - PAD
                if idx < 0:
                    conv_out[:d_+idx, f] += x[:d_+idx, -idx:, 0] * w[k]
                elif idx > 0:
                    conv_out[idx:, f] += x[:-idx, :d_-idx, 0] * w[k]
                else:
                    conv_out[:, f] += x[:, :, 0] * w[k]
            conv_out[:, f] += conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global average pooling
        pooled = conv_out.mean(axis=1)  # (b, nf)
        # Linear
        logits = pooled @ lin_W + lin_b  # (b, C)
        return logits, pooled, conv_out

    def softmax_cross_entropy(logits, y_true):
        # logits: (b, C)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # gradient of loss w.r.t logits
        grad = probs.copy()
        grad[np.arange(len(y_true)), y_true] -= 1.0
        grad /= len(y_true)
        loss = -np.log(probs[np.arange(len(y_true)), y_true] + 1e-12).mean()
        return loss, grad, probs

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            logits, pooled, conv_out = forward(x_batch)
            loss, grad_logits, _ = softmax_cross_entropy(logits, y_batch)

            # Backprop
            # Linear gradients
            grad_lin_W = pooled.T @ grad_logits + L2 * lin_W
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ lin_W.T  # (b, nf)

            # Pooling gradient (global average): distribute equally over d positions
            grad_conv_out = grad_pooled[:, None, :] / d_  # (b, 1, nf) -> broadcast to (b, d, nf)
            # ReLU mask
            grad_conv_out *= (conv_out > 0)

            # Conv gradients
            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(N_FILTERS):
                g_f = grad_conv_out[:, :, f]  # (b, d)
                grad_conv_b[f] = g_f.sum()
                for k in range(KERNEL_SIZE):
                    idx_k = k - PAD
                    if idx_k < 0:
                        # x indices: 0 .. d_+idx_k-1, g indices: -idx_k .. d_-1
                        grad_conv_W[f, k] = (x_batch[:d_+idx_k, -idx_k:, 0] * g_f[:, -idx_k:]).sum()
                    elif idx_k > 0:
                        grad_conv_W[f, k] = (x_batch[:-idx_k, :d_-idx_k, 0] * g_f[:, idx_k:]).sum()
                    else:
                        grad_conv_W[f, k] = (x_batch[:, :, 0] * g_f).sum()

            grads = [grad_conv_W, grad_conv_b, grad_lin_W, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, N_FILTERS, KERNEL_SIZE, C)
    body = (mean.tobytes() + std.tobytes() +
            conv_W.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            lin_W.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1).
 * Weights format matches train.py. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], nf = hd[2], ks = hd[3], C = hd[4];
    int pad = ks / 2;
    /* Expected size: 20 + 4*(2*d + nf*ks + nf + nf*C + C) */
    long expected = 20L + 4L * (2L*d + (long)nf*ks + nf + (long)nf*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)nf * ks;
    const float *lin_W = conv_b + nf;
    const float *lin_b = lin_W + (long)nf * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * d * nf);
    float *pooled = malloc(sizeof(float) * nf);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Normalize */
        float x_norm[64];  /* d <= 64 per card */
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        /* Conv1D + ReLU */
        for (int f = 0; f < nf; f++) {
            const float *w = conv_W + (long)f * ks;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < ks; kk++) {
                    int idx = t - pad + kk;
                    if (idx >= 0 && idx < d) sum += x_norm[idx] * w[kk];
                }
                conv_out[t * nf + f] = fmaxf(sum, 0.0f);
            }
        }

        /* Global average pooling */
        for (int f = 0; f < nf; f++) {
            float s = 0.0f;
            for (int t = 0; t < d; t++) s += conv_out[t * nf + f];
            pooled[f] = s / d;
        }

        /* Linear */
        for (int c = 0; c < C; c++) {
            float s = lin_b[c];
            for (int f = 0; f < nf; f++) s += pooled[f] * lin_W[(long)f * C + c];
            logits[c] = s;
        }

        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```