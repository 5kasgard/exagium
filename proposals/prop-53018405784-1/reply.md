```hypothesis
Family: label-cnn1d (1D convolutional net with one conv layer, global average pooling, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that convolutions detect better than per-position linear weights. The tiny model (≈100 params) fits the 4k training set and runs fast in C.
Failure signal: Dev accuracy ≤ label-linear, or training diverges (non-deterministic weights).
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (L,1) -> Conv1D(filters=16, kernel=3, padding='same') -> ReLU -> GlobalAvgPool -> Linear(2).
Weights layout (little-endian):
  int32 magic=0x434E4E31, filters, kernel, L, C
  float32 conv_w[filters][kernel], conv_b[filters], fc_w[filters][C], fc_b[C]
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1."""
import json, math, struct, sys

import numpy as np

FILTERS, KERNEL, SEED = 16, 3, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E4E31  # "CNN1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    L = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, L)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize to [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (n, L)
    Xf = Xf[:, :, None]  # (n, L, 1)

    rng = np.random.default_rng(SEED)
    # He init for conv
    std = math.sqrt(2.0 / (KERNEL * 1))
    conv_w = (rng.normal(0, std, (FILTERS, KERNEL)).astype(np.float32))
    conv_b = np.zeros(FILTERS, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def conv1d(x, w, b):
        # x: (B, L, 1), w: (F, K), b: (F,) -> (B, L, F)
        B, L, _ = x.shape
        F, K = w.shape
        pad = K // 2
        xp = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
        out = np.zeros((B, L, F), np.float32)
        for f in range(F):
            for k in range(K):
                out[:, :, f] += xp[:, k:k+L, 0] * w[f, k]
            out[:, :, f] += b[f]
        return out

    def forward(x):
        h = conv1d(x, conv_w, conv_b)
        h = np.maximum(h, 0)
        h = h.mean(axis=1)  # global avg pool -> (B, F)
        logits = h @ fc_w + fc_b
        return logits, h

    def softmax_grad(logits, y_idx):
        # logits (B, C), y_idx (B,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xf[idx], y[idx]
            logits, h = forward(xb)
            g = softmax_grad(logits, yb)  # (B, C)
            # fc gradients
            g_fc_w = h.T @ g + L2 * fc_w
            g_fc_b = g.sum(axis=0)
            # backprop through pool (average)
            g_h = g @ fc_w.T  # (B, F)
            g_h /= L  # because pool was mean over L
            # ReLU
            g_h *= (h > 0)
            # conv gradients
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            B, L, _ = xb.shape
            pad = KERNEL // 2
            xp = np.pad(xb, ((0,0),(pad,pad),(0,0)), mode='constant')
            for f in range(FILTERS):
                for k in range(KERNEL):
                    g_conv_w[f, k] = (xp[:, k:k+L, 0] * g_h[:, f]).sum() + L2 * conv_w[f, k]
                g_conv_b[f] = g_h[:, f].sum()
            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<5i", MAGIC, FILTERS, KERNEL, L, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: L bytes (quantized samples). Output: one byte class (0/1). */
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
    int FILTERS = hd[1], KERNEL = hd[2], L = hd[3], C = hd[4];
    if (C != 2 || L != 64 || KERNEL != 3 || FILTERS != 16) { fprintf(stderr, "unsupported arch\n"); return 3; }
    long expected = 20 + (long)FILTERS * KERNEL * 4 + FILTERS * 4 + (long)FILTERS * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + (long)FILTERS * KERNEL;
    const float *fc_w = conv_b + FILTERS;
    const float *fc_b = fc_w + (long)FILTERS * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * FILTERS * L);
    float *pool = malloc(sizeof(float) * FILTERS);
    float *logits = malloc(sizeof(float) * C);
    int pad = KERNEL / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }
        /* Normalize and store in a local float array for convolution */
        float in[64];
        for (int j = 0; j < L; j++) in[j] = (xi[j] - 127.5f) / 127.5f;
        /* Conv1D with padding='same' */
        for (int f = 0; f < FILTERS; f++) {
            for (int j = 0; j < L; j++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < KERNEL; kk++) {
                    int idx = j + kk - pad;
                    float val = (idx >= 0 && idx < L) ? in[idx] : 0.0f;
                    sum += val * conv_w[(long)f * KERNEL + kk];
                }
                h[(long)f * L + j] = sum > 0.0f ? sum : 0.0f; /* ReLU */
            }
        }
        /* Global average pooling */
        for (int f = 0; f < FILTERS; f++) {
            float sum = 0.0f;
            for (int j = 0; j < L; j++) sum += h[(long)f * L + j];
            pool[f] = sum / L;
        }
        /* Linear layer */
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < FILTERS; f++) sum += pool[f] * fc_w[(long)f * C + c];
            logits[c] = sum;
        }
        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```