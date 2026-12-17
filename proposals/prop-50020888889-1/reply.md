```hypothesis
Family: label-conv1d (1D convolutional net with weight sharing). The 64-sample windows contain local anomalies (spike, level shift, frequency change) at unknown positions; a small causal‑same convolution (8 filters, kernel 5) followed by global average pooling and a linear head gives translation invariance that the per‑position linear model lacks. We expect >1% absolute accuracy gain over label-linear on dev. If dev accuracy does not beat label-linear, the hypothesis fails.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences (deterministic, numpy only).
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, padding=2) -> ReLU
-> GlobalAvgPool -> Linear(2) -> softmax. Adam lr=3e-3, L2=1e-4, batch=64, epochs≤100.
Weights: magic 0x434F4E31, d, C_in, C_out, K, classes; float32 mu[d], sd[d],
conv_w[C_out*K], conv_b[C_out], fc_w[C_out*classes], fc_b[classes]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
C_OUT, K = 8, 5
MAGIC = 0x434F4E31  # 'CON1'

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X.astype(np.float32) - mu) / sd)[:, :, None]  # (n, d, 1)

    rng = np.random.default_rng(SEED)
    # conv weights: (C_out, K)
    W_conv = (rng.uniform(-1, 1, (C_OUT, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(C_OUT, np.float32)
    # fc weights: (C_out, C)
    W_fc = (rng.uniform(-1, 1, (C_OUT, C)) * math.sqrt(6.0 / C_OUT)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # precompute padded windows for conv forward
    pad = K // 2
    X_pad = np.pad(X_norm, ((0,0),(pad,pad),(0,0)), mode='constant')  # (n, d+2*pad, 1)
    # sliding windows: (n, d, K)
    from numpy.lib.stride_tricks import sliding_window_view
    X_win = sliding_window_view(X_pad, (K,1), axis=(1,2)).reshape(n, d, K)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_win = X_win[idx]          # (b, d, K)
            yy = y[idx]                 # (b,)
            b = len(yy)

            # forward
            conv_out = x_win @ W_conv.T + b_conv        # (b, d, C_out)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)            # (b, C_out)
            logits = pool_out @ W_fc + b_fc             # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b                      # (b, C)

            # backward fc
            grad_W_fc = pool_out.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_fc.T             # (b, C_out)

            # backward pool (global avg)
            grad_relu = grad_pool[:, None, :] / d        # (b, 1, C_out) -> broadcast to (b, d, C_out)

            # backward relu
            grad_conv = grad_relu * (conv_out > 0)

            # backward conv
            grad_W_conv = np.einsum('bdc,bdk->ck', grad_conv, x_win) + L2 * W_conv
            grad_b_conv = grad_conv.sum(axis=(0,1))
            grad_x_win = grad_conv @ W_conv              # (b, d, K)

            # backward padding: accumulate gradients to X_pad (only original positions)
            grad_x_pad = np.zeros_like(X_pad[idx])
            for k in range(K):
                grad_x_pad[:, k:k+d, 0] += grad_x_win[:, :, k]
            grad_x = grad_x_pad[:, pad:pad+d, :]         # (b, d, 1)

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    out = struct.pack("<6i", MAGIC, d, 1, C_OUT, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Weights format (little-endian):
 *   int32 magic=0x434F4E31, d, C_in, C_out, K, classes
 *   float32 mu[d], sd[d]
 *   float32 conv_w[C_out*K], conv_b[C_out]
 *   float32 fc_w[C_out*classes], fc_b[classes]
 * Input record: d bytes. Output record: 1 byte (class index). */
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
    if (nw < 24 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C_in = hd[2], C_out = hd[3], K = hd[4], C = hd[5];
    if (C_in != 1 || C != 2 || d != 64 || K != 5 || C_out != 8) {
        fprintf(stderr, "unsupported dims\n"); return 3;
    }
    long expected = 24 + 4L*(2*d + C_out*K + C_out + C_out*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 6);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + C_out * K;
    const float *fc_w = conv_b + C_out;
    const float *fc_b = fc_w + C_out * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(C_out * d * sizeof(float));
    float *pool = malloc(C_out * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        float x_norm[64];
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d same padding (pad=2)
        int pad = K/2;
        for (int c = 0; c < C_out; c++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[c];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) sum += x_norm[idx] * conv_w[c*K + kk];
                }
                conv_out[c*d + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pool
        for (int c = 0; c < C_out; c++) {
            float s = 0;
            for (int t = 0; t < d; t++) s += conv_out[c*d + t];
            pool[c] = s / d;
        }

        // fc
        for (int cl = 0; cl < C; cl++) {
            float s = fc_b[cl];
            for (int c = 0; c < C_out; c++) s += pool[c] * fc_w[c*C + cl];
            logits[cl] = s;
        }

        // argmax
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```