```hypothesis
Family: label-cnn1d
Reason: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a tiny 1D CNN (8 filters, kernel 3) with global max pooling can detect these better than per-position linear models while adding only ~180 parameters.
Failure: If dev accuracy does not beat label-linear by ≥0.5% absolute, or inference cost exceeds 2× label-linear, the family is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> conv1d(8 filters, kernel=3, pad=1) -> ReLU -> global max pool -> linear(2) -> softmax.
Exported weights: magic 0x434E4E31, d, C, K, F; float32 mean[d], std[d], conv_W[F*K], conv_b[F], fc_W[F*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (same schedule as label-linear)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
# Model dimensions
K = 3          # kernel size
F = 8          # number of filters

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

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position z-score statistics
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std   # (n, d)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    # Conv: He init for ReLU
    conv_W = (rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32))
    conv_b = np.zeros(F, dtype=np.float32)
    # FC: Xavier init
    fc_W = (rng.normal(0, math.sqrt(2.0 / (F + C)), size=(F, C)).astype(np.float32))
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Pre-padded input for convolution (pad 1 on each side)
    X_pad = np.pad(X_norm, ((0,0),(1,1)), mode='constant')   # (n, d+2)

    # Training loop
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_pad = X_pad[idx]          # (b, d+2)
            yy = y[idx]                 # (b,)
            b = x_pad.shape[0]

            # ----- Forward -----
            # Conv + ReLU: (b, F, d)
            conv_out = np.zeros((b, F, d), dtype=np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, f, :] += x_pad[:, k:k+d] * conv_W[f, k]
                conv_out[:, f, :] += conv_b[f]
            relu_out = np.maximum(conv_out, 0)

            # Global max pool over time -> (b, F)
            pool_out = relu_out.max(axis=2)
            pool_argmax = relu_out.argmax(axis=2)   # (b, F)

            # Linear -> logits (b, C)
            logits = pool_out @ fc_W + fc_b

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b   # (b, C)

            # ----- Backward -----
            # FC gradients
            grad_fc_W = pool_out.T @ grad_logits + L2 * fc_W
            grad_fc_b = grad_logits.sum(axis=0)

            # Pooling gradient: scatter to argmax positions
            grad_relu = np.zeros_like(relu_out)
            for f in range(F):
                grad_relu[np.arange(b), f, pool_argmax[:, f]] = grad_logits @ fc_W[f, :].T

            # ReLU gradient
            grad_conv = grad_relu * (conv_out > 0)

            # Conv gradients
            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                grad_conv_b[f] = grad_conv[:, f, :].sum()
                for k in range(K):
                    grad_conv_W[f, k] = (grad_conv[:, f, :] * x_pad[:, k:k+d]).sum()
            grad_conv_W += L2 * conv_W

            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ----- Export weights -----
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, C, K, F)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_W.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_W.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic 0x434E4E31, int32 d, C, K, F; float32 mean[d], std[d],
 * conv_W[F*K], conv_b[F], fc_W[F*C], fc_b[C]. All little-endian. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t*)wb;
    if (nw < 20 || hdr[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], C = hdr[2], K = hdr[3], F = hdr[4];
    if (d != 64 || C != 2 || K != 3 || F != 8) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // Expected size: 20 + 4*(d + d + F*K + F + F*C + C)
    long expected = 20 + 4L*(d + d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *ptr = (float*)(hdr + 5);
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *conv_W = ptr; ptr += F*K;
    float *conv_b = ptr; ptr += F;
    float *fc_W = ptr; ptr += F*C;
    float *fc_b = ptr;

    uint8_t *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float x_norm[64];
    float conv_out[8][64];
    float pool_out[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution with padding=1 (zero)
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1; // kk=0 -> j-1, kk=1 -> j, kk=2 -> j+1
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    acc += val * conv_W[f*K + kk];
                }
                conv_out[f][j] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f][0];
            for (int j = 1; j < d; j++) if (conv_out[f][j] > mx) mx = conv_out[f][j];
            pool_out[f] = mx;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pool_out[f] * fc_W[f*C + c];
            logits[c] = acc;
        }

        // Argmax (first max wins)
        uint8_t best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```