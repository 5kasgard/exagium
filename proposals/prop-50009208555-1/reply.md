```hypothesis
Family: label-tinycnn — a tiny 1D CNN (8 filters, kernel 3, ReLU) + linear classifier on flattened features.
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a small convolutional layer captures them better than a fully-connected linear model while adding only ~500 parameters. Inference cost stays low (O(d·F·K) ≈ 1500 multiply-adds).
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5 pp, the extra complexity is not justified.
```

```python
"""label-tinycnn: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → conv1d(F=8, K=3, stride=1, no padding) → ReLU → flatten → linear(C=2).
Training: Adam, lr=1e-3, L2=1e-4, batch=64, epochs=50 (deterministic seed=1)."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
F = 8          # number of filters
K = 3          # kernel size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50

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
    L = d - K + 1               # conv output length
    rng = np.random.default_rng(SEED)

    # Per-position z-score normalization (same as label-linear)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)   # (N, d)

    # Initialize parameters
    # conv_w: (F, K), conv_b: (F,)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # linear_w: (L*F, C), linear_b: (C,)
    linear_w = (rng.normal(0, math.sqrt(2.0 / (L*F)), (L*F, C))).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    N = X_norm.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]           # (B, d)
            yy = y[idx]               # (B,)

            # Forward
            # conv: (B, L, F)
            conv_out = np.zeros((len(idx), L, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x[:, k:k+L] * conv_w[f, k]
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)          # (B, L, F)
            flat = relu_out.reshape(len(idx), -1)       # (B, L*F)
            logits = flat @ linear_w + linear_b         # (B, C)

            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = probs / len(yy)               # (B, C)

            # Backprop linear
            grad_linear_w = flat.T @ grad_logits + L2 * linear_w
            grad_linear_b = grad_logits.sum(axis=0)
            grad_flat = grad_logits @ linear_w.T        # (B, L*F)

            # Backprop ReLU
            grad_relu = grad_flat.reshape(len(idx), L, F) * (conv_out > 0)

            # Backprop conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                grad_conv_b[f] = grad_relu[:, :, f].sum()
                for k in range(K):
                    grad_conv_w[f, k] = (x[:, k:k+L] * grad_relu[:, :, f]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights.bin
    # Format: magic, d, K, F, C, mean[d], std[d], conv_w[F*K], conv_b[F], linear_w[(L*F)*C], linear_b[C]
    magic = 0x434E4E54  # 'TNNC'
    L = d - K + 1
    expected_size = 4*5 + 4*(d + d + F*K + F + L*F*C + C)
    out = struct.pack("<5i", magic, d, K, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += linear_w.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()
    assert len(out) == expected_size, f"size mismatch {len(out)} vs {expected_size}"
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int L = d - K + 1;  // 62
    long expected = 20L + 4L*(d + d + F*K + F + L*F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += F*K;
    const float *conv_b = ptr; ptr += F;
    const float *linear_w = ptr; ptr += L*F*C;
    const float *linear_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc(L * F * sizeof(float));
    float *flat = malloc(L * F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        // Conv1d + ReLU
        for (int f = 0; f < F; f++) {
            float bias = conv_b[f];
            for (int l = 0; l < L; l++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[l + kk] * conv_w[f*K + kk];
                }
                conv_out[l*F + f] = sum > 0 ? sum : 0;
            }
        }

        // Flatten (already in conv_out as L*F contiguous)
        memcpy(flat, conv_out, L*F*sizeof(float));

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int m = 0; m < L*F; m++) sum += flat[m] * linear_w[m*C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```