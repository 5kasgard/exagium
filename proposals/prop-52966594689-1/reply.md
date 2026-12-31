```hypothesis
The anomalies (spike, level shift, frequency change) are temporal patterns poorly captured by per-position linear models. A tiny 1D CNN on per-position normalized inputs (z-scored per sample index) can learn local pattern detectors (e.g., edges for spikes, sustained offsets for level shifts, periodicity changes) with very few parameters. Global max-pooling then aggregates over time. If dev accuracy does not exceed 0.97 (label-linear's 0.9695) or instructions per item exceed 5000, the approach fails.
```

```python
"""normcnn: tiny 1D CNN on per-position z-scored bytes.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score -> Conv1d(1->F, K=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(F->C).
Hyperparameters: F=8, K=3, epochs=60, batch=64, lr=1e-3, L2=1e-4, Adam.
Weights format: magic(0x4E434E4D), d, C, F, K; float32 mean[d], std[d], conv_w[F,K], conv_b[F], lin_w[F,C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
F, K = 8, 3          # filters, kernel size
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 60
PAD = K // 2         # 1 for K=3

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position z-score on training data
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd)  # (n, d)

    # model parameters
    rng = np.random.default_rng(SEED)
    # conv: (F, K)
    W_conv = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # linear: (F, C)
    W_lin = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]
            B = x.shape[0]

            # --- forward ---
            # im2col for conv: (B, d, K) -> (B*d, K)
            x_pad = np.pad(x, ((0,0), (PAD, PAD)), mode='constant')  # (B, d+2)
            cols = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (B, d, K)
            cols_flat = cols.reshape(-1, K)                                # (B*d, K)
            conv_out = cols_flat @ W_conv.T + b_conv                       # (B*d, F)
            conv_out = conv_out.reshape(B, d, F)                           # (B, d, F)
            relu_out = np.maximum(conv_out, 0)                             # (B, d, F)
            # global max pool over time
            pool_out = relu_out.max(axis=1)                                # (B, F)
            logits = pool_out @ W_lin + b_lin                              # (B, C)

            # softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B                                        # (B, C)

            # --- backward ---
            # linear
            grad_W_lin = pool_out.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T                              # (B, F)

            # max pool: gradient routed to max positions
            grad_relu = np.zeros_like(relu_out)                            # (B, d, F)
            max_idx = relu_out.argmax(axis=1)                              # (B, F)
            for b in range(B):
                for f in range(F):
                    grad_relu[b, max_idx[b, f], f] = grad_pool[b, f]

            # ReLU mask
            grad_conv = grad_relu * (conv_out > 0)                         # (B, d, F)

            # conv
            grad_conv_flat = grad_conv.reshape(-1, F)                      # (B*d, F)
            grad_W_conv = grad_conv_flat.T @ cols_flat + L2 * W_conv       # (F, K)
            grad_b_conv = grad_conv_flat.sum(axis=0)                       # (F,)

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x4E434E4D  # 'NCNM'
    out = struct.pack("<5i", magic, d, C, F, K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* normcnn inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   uint32 magic=0x4E434E4D, int32 d, C, F, K
 *   float32 mean[d], std[d]
 *   float32 conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C] */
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
    if (nw < 20 || hdr[0] != 0x4E434E4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdr[1], C = hdr[2], F = hdr[3], K = hdr[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)d*2*4 + (size_t)F*K*4 + (size_t)F*4 + (size_t)F*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *p = (float*)(wb + 20);
    float *mean = p; p += d;
    float *std  = p; p += d;
    float *conv_w = p; p += F*K;
    float *conv_b = p; p += F;
    float *lin_w  = p; p += F*C;
    float *lin_b  = p;

    uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const uint8_t *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv1d with padding=1 (K=3)
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // pad=1
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    sum += val * conv_w[f*K + kk];
                }
                conv_out[t*F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[t*F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * lin_w[f*C + c];
            logits[c] = sum;
        }

        // argmax
        uint8_t best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```