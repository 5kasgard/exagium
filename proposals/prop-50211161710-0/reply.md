```hypothesis
We propose label-1dcnn: a 1D convolutional network with 8 filters of kernel size 3, global max pooling, and a 2-class linear head. Anomalies (spikes, level/frequency shifts) are local temporal deviations from a smooth sinusoid; small convolutions capture such patterns better than a linear model on raw bytes. The model adds only ~700 bytes of weights and ~1.5k multiply-adds per item. If dev accuracy does not exceed label-linear by at least 1%, the hypothesis is falsified.
```

```python
"""label-1dcnn: 1D CNN for fixed-size byte sequences (anomaly detection).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Exports: magic 0x414E4F4D, d, H, C, K; float32 mean[d], std[d], conv_w[H][K], conv_b[H], dense_w[H][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

H = 8          # number of conv filters
K = 3          # kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # per-position z-scoring
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X.astype(np.float32) - mean) / std).reshape(-1, d, 1)  # (n, d, 1)

    # He initialization
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (H, K))).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    dense_w = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d, 1)
            yy = y[idx]          # (b,)
            b = x.shape[0]

            # forward
            # pad x with zeros on both sides: (b, d+2, 1)
            xpad = np.pad(x, ((0,0),(1,1),(0,0)), mode='constant')
            # conv: for each filter, slide kernel
            conv_out = np.zeros((b, d, H), np.float32)
            for f in range(H):
                # vectorized over batch and positions
                for k in range(K):
                    conv_out[:, :, f] += xpad[:, k:k+d, 0] * conv_w[f, k]
                conv_out[:, :, f] += conv_b[f]
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)                 # (b, H)
            logits = pool_out @ dense_w + dense_b           # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b                          # (b, C)

            # backward dense
            grad_dense_w = pool_out.T @ grad_logits + L2 * dense_w
            grad_dense_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ dense_w.T               # (b, H)

            # backward pool (max pooling)
            grad_relu = np.zeros_like(relu_out)
            max_idx = relu_out.argmax(axis=1)                # (b, H)
            for i in range(b):
                for f in range(H):
                    grad_relu[i, max_idx[i, f], f] = grad_pool[i, f]

            # backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(H):
                grad_conv_b[f] = grad_conv[:, :, f].sum()
                for k in range(K):
                    grad_conv_w[f, k] = (xpad[:, k:k+d, 0] * grad_conv[:, :, f]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x414E4F4D
    out = struct.pack("<5i", magic, d, H, C, K)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-1dcnn inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || H != 8 || C != 2 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)H * K + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)H * K;
    const float *dense_w = conv_b + H;
    const float *dense_b = dense_w + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * H);
    float *pool_out = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding=1 (zero pad)
        for (int f = 0; f < H; f++) {
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int pos = j + kk - 1;
                    if (pos >= 0 && pos < d) {
                        sum += xn[pos] * conv_w[f * K + kk];
                    }
                }
                // ReLU
                conv_out[j * H + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pooling
        for (int f = 0; f < H; f++) {
            float m = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j * H + f];
                if (v > m) m = v;
            }
            pool_out[f] = m;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < H; f++) {
                sum += pool_out[f] * dense_w[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```