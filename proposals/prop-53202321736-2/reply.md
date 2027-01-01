```hypothesis
Family: label-cnn1d — a tiny 1D CNN (two conv layers + global pooling + linear) for temporal anomaly detection.
Why: Anomalies are temporal patterns (spikes, level shifts, frequency changes) that convolutions capture; linear model ignores time structure.
Failure signal: dev accuracy ≤ label-linear (expected ~94%) or inference cost > 2× label-linear.
```
```python
"""label-cnn1d: 1D CNN for anomaly detection on 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Input(64,1) -> Conv1(8,k5,s1,p2) -> ReLU -> Conv2(16,k3,s1,p1) -> ReLU -> GAP -> Linear(2)
Per-position z-score normalization from training data. Adam, LR=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Deterministic (seed=1). Exports: magic, d=64, C=2, norm_mean[64], norm_std[64], conv1_w[8,1,5], conv1_b[8], conv2_w[16,8,3], conv2_b[16], fc_w[16,2], fc_b[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
C1_OUT, C1_K, C2_OUT, C2_K = 8, 5, 16, 3
MAGIC = 0x434E4E31  # 'CNN1' LE


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std  # (n, 64)

    # Reshape for conv: (n, 1, 64) - channel first for easier indexing
    X_in = X_norm[:, None, :]  # (n, 1, 64)

    # He initialization
    W1 = (rng.normal(0, math.sqrt(2.0 / (1 * C1_K)), (C1_OUT, 1, C1_K)).astype(np.float32))
    b1 = np.zeros(C1_OUT, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / (C1_OUT * C2_K)), (C2_OUT, C1_OUT, C2_K)).astype(np.float32))
    b2 = np.zeros(C2_OUT, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / C2_OUT), (C2_OUT, C)).astype(np.float32))
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_in.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    def forward(z, train=True):
        # z: (batch, 1, 64)
        # Conv1: (8,1,5) -> (batch, 8, 64) with padding 2
        b = z.shape[0]
        # pad
        z_pad = np.pad(z, ((0,0),(0,0),(2,2)), mode='constant')
        h1 = np.zeros((b, C1_OUT, 64), np.float32)
        for c_out in range(C1_OUT):
            for k in range(C1_K):
                h1[:, c_out, :] += z_pad[:, 0, k:k+64] * W1[c_out, 0, k]
        h1 += b1[None, :, None]
        h1 = np.maximum(h1, 0)  # ReLU

        # Conv2: (16,8,3) -> (batch, 16, 64) with padding 1
        h1_pad = np.pad(h1, ((0,0),(0,0),(1,1)), mode='constant')
        h2 = np.zeros((b, C2_OUT, 64), np.float32)
        for c_out in range(C2_OUT):
            for c_in in range(C1_OUT):
                for k in range(C2_K):
                    h2[:, c_out, :] += h1_pad[:, c_in, k:k+64] * W2[c_out, c_in, k]
        h2 += b2[None, :, None]
        h2 = np.maximum(h2, 0)  # ReLU

        # Global average pooling: (batch, 16)
        gap = h2.mean(axis=2)

        # Linear
        logits = gap @ W3 + b3  # (batch, 2)
        return logits, (z, h1, h2, gap)

    def backward(grad_logits, cache):
        z, h1, h2, gap = cache
        b = z.shape[0]
        # Linear grad
        grad_W3 = gap.T @ grad_logits  # (16, 2)
        grad_b3 = grad_logits.sum(axis=0)
        grad_gap = grad_logits @ W3.T  # (batch, 16)

        # GAP grad
        grad_h2 = grad_gap[:, :, None] / 64.0  # (batch, 16, 64)

        # ReLU grad
        grad_h2 *= (h2 > 0)

        # Conv2 grad
        h1_pad = np.pad(h1, ((0,0),(0,0),(1,1)), mode='constant')
        grad_W2 = np.zeros_like(W2)
        grad_b2 = grad_h2.sum(axis=(0, 2))
        grad_h1_pad = np.zeros_like(h1_pad)
        for c_out in range(C2_OUT):
            for c_in in range(C1_OUT):
                for k in range(C2_K):
                    grad_W2[c_out, c_in, k] = np.sum(grad_h2[:, c_out, :] * h1_pad[:, c_in, k:k+64])
                    grad_h1_pad[:, c_in, k:k+64] += grad_h2[:, c_out, :, None] * W2[c_out, c_in, k]
        grad_h1 = grad_h1_pad[:, :, 1:-1]  # remove padding

        # ReLU grad
        grad_h1 *= (h1 > 0)

        # Conv1 grad
        z_pad = np.pad(z, ((0,0),(0,0),(2,2)), mode='constant')
        grad_W1 = np.zeros_like(W1)
        grad_b1 = grad_h1.sum(axis=(0, 2))
        for c_out in range(C1_OUT):
            for k in range(C1_K):
                grad_W1[c_out, 0, k] = np.sum(grad_h1[:, c_out, :] * z_pad[:, 0, k:k+64])

        return [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

    t = 0
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_in[idx], y[idx]
            logits, cache = forward(xb)
            # Softmax + cross-entropy grad
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)

            grads = backward(grad_logits, cache)

            # L2 regularization
            for i, p in enumerate(params):
                if p.ndim > 1:  # weights only
                    grads[i] += L2 * p

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    W1, b1, W2, b2, W3, b3 = params
    out = struct.pack("<4i", MAGIC, d, 0, C)  # H=0 unused
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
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
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

#define MAX(a,b) ((a) > (b) ? (a) : (b))

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[3];
    if (d != 64 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *mean = p; p += 64;
    const float *std = p; p += 64;
    const float *W1 = p; p += 8 * 1 * 5;  // [8,1,5]
    const float *b1 = p; p += 8;
    const float *W2 = p; p += 16 * 8 * 3; // [16,8,3]
    const float *b2 = p; p += 16;
    const float *W3 = p; p += 16 * 2;     // [16,2]
    const float *b3 = p; p += 2;

    long expected = 16 + 4L * (64*2 + 8*5 + 8 + 16*8*3 + 16 + 16*2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers (stack-allocated, small)
    float in_norm[64];
    float h1[8][64];
    float h2[16][64];
    float gap[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize
        for (int j = 0; j < 64; j++) {
            in_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1: 8 filters, kernel 5, padding 2 -> 64
        for (int c = 0; c < 8; c++) {
            for (int t = 0; t < 64; t++) {
                float sum = b1[c];
                for (int k = 0; k < 5; k++) {
                    int idx = t + k - 2;
                    if (idx >= 0 && idx < 64) {
                        sum += in_norm[idx] * W1[(c * 1 * 5) + k];
                    }
                }
                h1[c][t] = MAX(sum, 0.0f);  // ReLU
            }
        }

        // Conv2: 16 filters, kernel 3, padding 1 -> 64
        for (int c = 0; c < 16; c++) {
            for (int t = 0; t < 64; t++) {
                float sum = b2[c];
                for (int c_in = 0; c_in < 8; c_in++) {
                    for (int k = 0; k < 3; k++) {
                        int idx = t + k - 1;
                        if (idx >= 0 && idx < 64) {
                            sum += h1[c_in][idx] * W2[((c * 8 + c_in) * 3) + k];
                        }
                    }
                }
                h2[c][t] = MAX(sum, 0.0f);  // ReLU
            }
        }

        // Global average pooling
        for (int c = 0; c < 16; c++) {
            float sum = 0.0f;
            for (int t = 0; t < 64; t++) sum += h2[c][t];
            gap[c] = sum / 64.0f;
        }

        // Linear
        for (int c = 0; c < 2; c++) {
            float sum = b3[c];
            for (int u = 0; u < 16; u++) {
                sum += gap[u] * W3[u * 2 + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```