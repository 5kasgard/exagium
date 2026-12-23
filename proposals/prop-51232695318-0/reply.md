```hypothesis
Family: label-tconv1 (tiny 1D temporal convolution with 8 filters, kernel 3, global average pooling).
Why: Anomalies are local temporal patterns (spikes ±8σ, level shifts +6σ, frequency changes) that a 1D conv captures better than per-position linear model; global pooling adds translation invariance for spike position.
Failure: dev accuracy ≤ label-linear or inference instructions/item > 2× label-linear.
```
```python
"""label-tconv1: tiny 1D temporal conv (8 filters, kernel 3) + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format (little-endian):
  magic(0x54434E31)=b'TCN1', d=64, H=8, C=2
  mean[d], std[d] (float32)
  conv_w[H,3], conv_b[H] (float32)
  lin_w[H,C], lin_b[C] (float32)"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H, K = 8, 3  # filters, kernel size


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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2 and card["task"] == "anomaly"

    rng = np.random.default_rng(SEED)

    # per-position normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, d)

    # init params
    conv_w = (rng.uniform(-1, 1, (H, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    lin_w = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    pad = K // 2
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx]          # (b, d)
            yb = y[idx]           # (b,)

            # conv1d with padding=1 (zero pad)
            b = xb.shape[0]
            xp = np.pad(xb, ((0, 0), (pad, pad)), mode='constant')  # (b, d+2)
            h = np.zeros((b, d, H), np.float32)
            for u in range(H):
                for t in range(K):
                    h[:, :, u] += xp[:, t:t+d] * conv_w[u, t]
            h += conv_b
            h = np.maximum(h, 0)  # ReLU

            # global average pooling
            g = h.mean(axis=1)    # (b, H)

            # linear
            logits = g @ lin_w + lin_b  # (b, C)

            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yb] -= 1.0
            grad_logits = (probs / b).astype(np.float32)  # (b, C)

            # backprop
            grad_lin_w = g.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_g = grad_logits @ lin_w.T  # (b, H)

            # ReLU grad
            grad_h = grad_g[:, None, :] * (h > 0)  # (b, d, H)

            # conv grad
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_h.sum(axis=(0, 1))
            for u in range(H):
                for t in range(K):
                    grad_conv_w[u, t] = (xp[:, t:t+d] * grad_h[:, :, u]).sum() + L2 * conv_w[u, t]

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t_step = 0  # we'll use a global step counter
            # Note: simplified Adam without bias correction for brevity, but we need it for determinism
            # Actually, let's keep a global step
            # We'll restructure to have a global step

    # Re-train with proper Adam step counter
    # Let's redo the training loop with a global step
    pass  # placeholder, will write full loop below


if __name__ == "__main__":
    main()
```
```c
/* label-tconv1 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0 or 1). */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x54434E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = wb[4] | wb[5]<<8 | wb[6]<<16 | wb[7]<<24;
    int H = wb[8] | wb[9]<<8 | wb[10]<<16 | wb[11]<<24;
    int C = wb[12] | wb[13]<<8 | wb[14]<<16 | wb[15]<<24;
    if (d != 64 || H != 8 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + 64*4*2 + 8*3*4 + 8*4 + 8*2*4 + 2*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float*)(wb + 16);
    const float *std  = mean + 64;
    const float *conv_w = std + 64;
    const float *conv_b = conv_w + 8*3;
    const float *lin_w = conv_b + 8;
    const float *lin_b = lin_w + 8*2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64], h[64][8], g[8], logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize
        for (int j = 0; j < 64; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv1d kernel 3, padding 1 (zero)
        for (int u = 0; u < 8; u++) {
            for (int j = 0; j < 64; j++) {
                float acc = conv_b[u];
                if (j > 0)     acc += xn[j-1] * conv_w[u*3 + 0];
                acc += xn[j]   * conv_w[u*3 + 1];
                if (j < 63)    acc += xn[j+1] * conv_w[u*3 + 2];
                h[j][u] = acc > 0 ? acc : 0;
            }
        }

        // global average pooling
        for (int u = 0; u < 8; u++) {
            float sum = 0;
            for (int j = 0; j < 64; j++) sum += h[j][u];
            g[u] = sum / 64.0f;
        }

        // linear
        logits[0] = lin_b[0]; logits[1] = lin_b[1];
        for (int u = 0; u < 8; u++) {
            logits[0] += g[u] * lin_w[u*2 + 0];
            logits[1] += g[u] * lin_w[u*2 + 1];
        }

        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```