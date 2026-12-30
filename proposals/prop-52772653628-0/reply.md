```hypothesis
The anomaly task involves 64-sample quantized sinusoids where anomalies are local (spike), global (level shift), or spectral (frequency change). A tiny 1D CNN with per-position normalization, 8 filters of kernel 3, ReLU, global average pooling, and a 2-class linear head should capture temporal patterns better than per-byte linear models while remaining extremely fast. If dev accuracy does not exceed ~0.97 or inference cost exceeds ~5000 instructions/item, the architecture is insufficient for this task.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
F = 8          # number of filters
K = 3          # kernel size
PAD = 1        # padding to keep length 64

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

    rng = np.random.default_rng(SEED)

    # Per-position mean/std on training data (bytes 0..255)
    mean = X.mean(axis=0, dtype=np.float64)
    std = X.std(axis=0, dtype=np.float64)
    std[std == 0] = 1.0

    # Normalize to float32
    Z = ((X - mean) / std).astype(np.float32)  # (n, 64)
    Z = Z[:, :, None]  # (n, 64, 1)

    # Parameters
    conv_W = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_W = (rng.uniform(-1, 1, (F, 2)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(2, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (B, 64, 1)
            yy = y[idx]         # (B,)
            B = z.shape[0]

            # Pad
            z_pad = np.pad(z, ((0,0), (PAD, PAD), (0,0)), mode='constant')  # (B, 66, 1)
            # Patches: (B, 64, K)
            patches = np.lib.stride_tricks.sliding_window_view(z_pad, K, axis=1).squeeze(-1)  # (B, 64, K)

            # Forward conv
            conv_out = patches @ conv_W.T + conv_b  # (B, 64, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)        # (B, F)
            logits = pool_out @ fc_W + fc_b         # (B, 2)

            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = (probs / B).astype(np.float32)  # (B, 2)

            # Backprop fc
            dfc_W = pool_out.T @ dlogits + L2 * fc_W
            dfc_b = dlogits.sum(axis=0)
            dpool = dlogits @ fc_W.T  # (B, F)

            # Backprop pool (average)
            drelu = dpool[:, None, :] / 64.0  # (B, 1, F) -> broadcast to (B, 64, F)
            dconv = drelu * (conv_out > 0)

            # Backprop conv
            dconv_b = dconv.sum(axis=(0,1))
            dconv_W = dconv.transpose(0,2,1) @ patches  # (B, F, 64) @ (B, 64, K) -> sum over B: (F, K)
            dconv_W = dconv_W.sum(axis=0) + L2 * conv_W
            # dpatches not needed (input is fixed)

            grads = [dconv_W, dconv_b, dfc_W, dfc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic 'TINY' = 0x54494E59
    header = struct.pack("<5i", 0x54494E59, d, K, F, 2)
    # Order: mean[d], std[d], conv_W[F][K], conv_b[F], fc_W[F][2], fc_b[2]
    blob = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_W.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_W.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + blob)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static void *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc(*n ? *n : 1);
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
    if (nw < 20 || hd[0] != 0x54494E59) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *conv_W = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_W   = p; p += F * C;
    const float *fc_b   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64], zpad[66];
    float conv_out[64][8];
    float pool[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }
        // Pad
        zpad[0] = 0.0f; zpad[1] = 0.0f;
        memcpy(zpad + 2, z, d * sizeof(float));
        zpad[64] = 0.0f; zpad[65] = 0.0f;

        // Convolution + ReLU
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    acc += zpad[t + kk] * conv_W[f * K + kk];
                }
                conv_out[t][f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t][f];
            pool[f] = sum / d;
        }

        // Fully connected
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * fc_W[f * C + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```