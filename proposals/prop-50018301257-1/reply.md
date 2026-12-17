```hypothesis
Family: label-cnn1d (1D convolution + global average pooling + linear).
Why: Anomalies (spikes, level shifts, frequency changes) are local or spectral disruptions in a 64-sample sinusoid. A small 1D CNN with kernel size 3 can detect such patterns better than a per-position linear model, while staying tiny (≈700 bytes) and fast. The global pooling gives translation invariance to anomaly position.
Failure signal: If dev accuracy does not exceed label-linear, the anomalies may be too global or the model capacity too low; we would then need larger kernels or more filters.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, deterministic)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

NUM_FILTERS = 8
KERNEL_SIZE = 3
PADDING = 1  # same padding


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
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Per-position normalization (z-score)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = (X.astype(np.float32) - mu) / sd  # (n, d)

    # Initialize parameters
    # conv_w: (F, K)
    conv_w = rng.normal(0, np.sqrt(2.0 / (1 * KERNEL_SIZE)), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # fc_w: (F, C)
    fc_w = rng.normal(0, np.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, (SAMPLES + n - 1) // n)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (b, d)
            yy = y[idx]              # (b,)
            b = x.shape[0]

            # Forward: convolution with zero padding
            x_pad = np.pad(x, ((0, 0), (1, 1)), mode='constant')  # (b, d+2)
            conv_out = np.zeros((b, d, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    conv_out[:, :, f] += x_pad[:, k:k + d] * conv_w[f, k]
                conv_out[:, :, f] += conv_b[f]
            relu_out = np.maximum(conv_out, 0)
            pool = relu_out.mean(axis=1)                 # (b, F)
            logits = pool @ fc_w + fc_b                  # (b, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b                      # (b, C)

            # Backward
            grad_fc_w = pool.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_w.T             # (b, F)
            grad_relu = grad_pool[:, None, :] * (relu_out > 0)  # (b, d, F)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                grad_conv_b[f] = grad_relu[:, :, f].sum()
                for k in range(KERNEL_SIZE):
                    grad_conv_w[f, k] = (x_pad[:, k:k + d] * grad_relu[:, :, f]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Magic: 0x434E4E31 ("CNN1" little-endian)
    magic = 0x434E4E31
    out = struct.pack("<4i", magic, d, NUM_FILTERS, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 8 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    const long expected = 16L + 4L * (d * 2 + F * 3 + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + F * 3;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float x_norm[64];
    float pool[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Normalize */
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mu[j]) / sd[j];
        }

        /* Convolution + ReLU + Global Average Pooling */
        for (int f = 0; f < F; f++) {
            float acc = 0.0f;
            for (int j = 0; j < d; j++) {
                float val = conv_b[f];
                for (int kk = 0; kk < 3; kk++) {
                    int idx = j + kk - 1;
                    if (idx >= 0 && idx < d) val += x_norm[idx] * conv_w[f * 3 + kk];
                }
                if (val > 0.0f) acc += val;
            }
            pool[f] = acc / (float)d;
        }

        /* Linear layer */
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < F; f++) s += pool[f] * fc_w[f * C + c];
            scores[c] = s;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```