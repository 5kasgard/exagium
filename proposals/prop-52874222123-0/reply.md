```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear)
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in 64-sample windows.
A small 1D CNN with 8 filters of kernel 5 can detect these motifs; global max pooling gives translation invariance.
The model has ~200 parameters, trains in seconds, and inference is ~2500 multiply-adds per window.
Failure: If dev accuracy does not exceed label-linear by ≥0.5% (absolute) at similar CPU cost.
```
```python
"""label-conv1d: 1D convolution (8 filters, kernel 5) + ReLU + global max pooling + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x434F4E56 ('CONV'), d=64, k=5, F=8, C=2
  float32 mean[d], std[d]
  float32 conv_w[F][k], conv_b[F]
  float32 lin_w[F][C], lin_b[C]
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters
F = 8           # number of filters
K = 5           # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    C = card["classes"]
    n, d = X.shape
    assert d == 64 and C == 2 and K == 5

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (n, d)

    # Initialize parameters
    # conv: F filters, each length K, single input channel
    scale = math.sqrt(6.0 / K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # linear: F -> C
    scale2 = math.sqrt(6.0 / F)
    lin_w = (rng.uniform(-1, 1, (F, C)) * scale2).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute padded indices for convolution (zero padding)
    # For each output position j (0..63), we need input indices j-2 .. j+2
    idx = np.arange(d)[:, None] + np.arange(K) - K//2   # (d, K)
    idx = np.clip(idx, 0, d-1)   # zero padding by clamping (will multiply by zero mask)
    mask = (idx >= 0) & (idx < d)   # (d, K) bool

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s+BATCH]
            x = Xn[idx_batch]          # (b, d)
            yy = y[idx_batch]          # (b,)

            # Forward
            # Convolution: for each filter, each position
            # x_padded: (b, d, K) -> gather using idx
            x_gather = x[:, idx]       # (b, d, K)
            x_gather = x_gather * mask.astype(np.float32)  # zero padding
            # conv: (b, d, F) = sum_K x_gather * conv_w[None, None, :, :]
            conv_out = np.einsum('bdk,fk->bdf', x_gather, conv_w) + conv_b  # (b, d, F)
            h = np.maximum(conv_out, 0)   # ReLU
            # Global max pooling over d
            pool = h.max(axis=1)          # (b, F)
            logits = pool @ lin_w + lin_b  # (b, C)

            # Softmax cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)   # (b, C)

            # Backward linear
            grad_lin_w = pool.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T   # (b, F)

            # Backward pooling (max)
            # argmax over d for each filter
            max_pos = h.argmax(axis=1)   # (b, F)
            grad_h = np.zeros_like(h)
            for b in range(len(idx_batch)):
                for f in range(F):
                    grad_h[b, max_pos[b, f], f] = grad_pool[b, f]

            # Backward ReLU
            grad_conv = grad_h * (conv_out > 0)

            # Backward convolution
            # grad_conv_w = sum_b sum_d grad_conv[b,d,f] * x_gather[b,d,k]
            grad_conv_w = np.einsum('bdf,bdk->fk', grad_conv, x_gather) + L2 * conv_w
            grad_conv_b = grad_conv.sum(axis=(0,1))

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, K, F, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434F4E56, d=64, k=5, F=8, C=2
 *   float32 mean[d], std[d]
 *   float32 conv_w[F][k], conv_b[F]
 *   float32 lin_w[F][C], lin_b[C]
 */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 8 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (2L*d + (long)F*K + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float conv_out[64][8];
    float pool[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j - K/2 + kk;
                    if (idx >= 0 && idx < d) sum += xn[idx] * w[kk];
                }
                conv_out[j][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[0][f];
            for (int j = 1; j < d; j++) if (conv_out[j][f] > mx) mx = conv_out[j][f];
            pool[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```