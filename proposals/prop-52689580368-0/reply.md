```hypothesis
Family: label-conv1d. A 1D convolutional network with per-position normalization, 16 filters of kernel size 5, ReLU, global max pooling, and a linear classifier. This captures local temporal patterns (spikes, shifts, frequency changes) better than a linear model. If dev accuracy does not exceed label-linear by at least 1%, the convolutional inductive bias is insufficient for this task.
```

```python
"""label-conv1d: 1D convolutional network for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(K=16, L=5, stride=1, valid) -> ReLU -> GlobalMaxPool -> Linear(2).
Training: Adam lr=1e-3, L2=1e-4, batch=64, epochs=50, seed=1. Deterministic.
Weights format: magic 0x434F4E56, int32 d,K,L,C; float32 mean[d], std[d], W_conv[K][L], b_conv[K], W_fc[C][K], b_fc[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
K = 16          # number of filters
L = 5           # kernel size
C = 2           # classes

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(X, L):
    """X: (B, d) -> (B, T, L) where T = d - L + 1"""
    B, d = X.shape
    T = d - L + 1
    strides = (X.strides[0], X.strides[1], X.strides[1])
    return np.lib.stride_tricks.as_strided(X, shape=(B, T, L), strides=strides).copy()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position normalization (ordinal)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)   # (n, d)

    # initialize weights
    W_conv = rng.uniform(-1, 1, (K, L)).astype(np.float32) * math.sqrt(6.0 / L)
    b_conv = np.zeros(K, np.float32)
    W_fc = rng.uniform(-1, 1, (C, K)).astype(np.float32) * math.sqrt(6.0 / K)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    T = d - L + 1  # 60

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (B, d)
            yy = y[idx]              # (B,)
            B = x.shape[0]

            # forward
            col = im2col(x, L)                 # (B, T, L)
            col_flat = col.reshape(-1, L)      # (B*T, L)
            conv_out = col_flat @ W_conv.T + b_conv   # (B*T, K)
            relu_out = np.maximum(conv_out, 0)
            relu_out_3d = relu_out.reshape(B, T, K)
            # global max pool with argmax
            max_vals = np.max(relu_out_3d, axis=1)   # (B, K)
            argmax = np.argmax(relu_out_3d, axis=1)  # (B, K)
            logits = max_vals @ W_fc.T + b_fc        # (B, C)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B                     # (B, C)

            # backward
            dW_fc = dlogits.T @ max_vals + L2 * W_fc
            db_fc = dlogits.sum(axis=0)
            dmax = dlogits @ W_fc                   # (B, K)

            # max pool gradient
            drelu_3d = np.zeros((B, T, K), np.float32)
            drelu_3d[np.arange(B)[:,None], argmax, np.arange(K)] = dmax
            drelu = drelu_3d.reshape(-1, K)         # (B*T, K)

            # ReLU gradient
            dconv = drelu * (conv_out > 0)

            # conv gradient
            dW_conv = dconv.T @ col_flat + L2 * W_conv
            db_conv = dconv.sum(axis=0)

            grads = [dW_conv, db_conv, dW_fc, db_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, K, L, C)
    blob = (mean.tobytes() + std.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + blob)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    uint8_t *wbytes = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbytes;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || K != 16 || L != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int T = d - L + 1;  // 60

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)K * L;
    const float *W_fc = b_conv + K;
    const float *b_fc = W_fc + (long)C * K;

    long expected = 20 + 4L * (2L * d + (long)K * L + K + (long)C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *col = malloc(sizeof(float) * T * L);
    float *conv_out = malloc(sizeof(float) * T * K);
    float *max_vals = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize and im2col
        for (int t = 0; t < T; t++) {
            for (int l = 0; l < L; l++) {
                int idx = t + l;
                float val = (xi[idx] - mean[idx]) / std[idx];
                col[t * L + l] = val;
            }
        }

        // convolution + ReLU
        for (int t = 0; t < T; t++) {
            for (int f = 0; f < K; f++) {
                float sum = b_conv[f];
                for (int l = 0; l < L; l++) {
                    sum += col[t * L + l] * W_conv[f * L + l];
                }
                conv_out[t * K + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < K; f++) {
            float m = conv_out[f];
            for (int t = 1; t < T; t++) {
                float v = conv_out[t * K + f];
                if (v > m) m = v;
            }
            max_vals[f] = m;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < K; f++) {
                sum += max_vals[f] * W_fc[c * K + f];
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