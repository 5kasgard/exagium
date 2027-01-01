```hypothesis
A tiny 1D CNN (8 filters, kernel 5) on normalized byte values with global max pooling and a linear head captures local anomaly patterns (spikes, level shifts, frequency changes) better than a linear model. With only 66 float parameters it should be faster than label-linear while improving accuracy. If dev accuracy does not exceed label-linear, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
EPOCHS = 100
BATCH = 64
LR = 1e-3
L2 = 1e-4
SEED = 1
F, K = 8, 5          # 8 filters, kernel size 5
C = 2                # classes
IN_LEN = 64
L = IN_LEN - K + 1   # 60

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
    n = X.shape[0]
    # Normalize bytes to [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)
    # He init for conv (in_channels=1)
    W_conv = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # He init for fc
    W_fc = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xf[idx]          # (B, 64)
            yb = y[idx]           # (B,)

            # im2col: (B, L, K)
            x_col = np.lib.stride_tricks.sliding_window_view(xb, K, axis=1)
            # Conv: (B, L, F)
            conv = np.einsum('blk,fk->blf', x_col, W_conv) + b_conv
            relu = np.maximum(conv, 0)
            # Max pool over L, keep argmax for backward
            argmax = np.argmax(relu, axis=1)   # (B, F)
            pool = np.take_along_axis(relu, argmax[:, None, :], axis=1).squeeze(1)  # (B, F)

            # Linear
            logits = pool @ W_fc + b_fc        # (B, C)
            # Softmax cross-entropy
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            dlogits = probs / len(yb)          # (B, C)

            # Backprop linear
            dW_fc = pool.T @ dlogits + L2 * W_fc
            db_fc = np.sum(dlogits, axis=0)
            dpool = dlogits @ W_fc.T           # (B, F)

            # Backprop max pool
            drelu = np.zeros_like(relu)
            drelu[np.arange(len(yb))[:, None], argmax, np.arange(F)] = dpool

            # Backprop ReLU
            dconv = drelu * (conv > 0)

            # Backprop conv
            dW_conv = np.einsum('blf,blk->fk', dconv, x_col) + L2 * W_conv
            db_conv = np.sum(dconv, axis=(0, 1))

            grads = [dW_conv, db_conv, dW_fc, db_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights: magic, F, K, IN_LEN, C, then floats
    magic = 0x434F4E56  # "CONV"
    header = struct.pack("<5i", magic, F, K, IN_LEN, C)
    body = (W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], K = hd[2], IN_LEN = hd[3], C = hd[4];
    if (F != 8 || K != 5 || IN_LEN != 64 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64];
    float conv_out[60];
    float pool_out[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize to [-1,1]
        for (int j = 0; j < 64; j++) in_f[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution + ReLU + max pool per filter
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int l = 0; l < 60; l++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += in_f[l + kk] * W_conv[f * K + kk];
                }
                if (sum < 0) sum = 0;
                if (sum > maxv) maxv = sum;
            }
            pool_out[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_fc[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```