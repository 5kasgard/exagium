```hypothesis
Family: label-conv1d – a 1D convolutional network with 8 filters (kernel 5), ReLU, global max-pooling, and a linear head.
Why: anomalies are local temporal patterns (spikes, edges, frequency changes) that convolution captures better than a linear model.
Falsification: if dev accuracy does not exceed label-linear by ≥0.5 pp, the added complexity is not justified.
```

```python
"""label-conv1d: 1D conv (8 filters, kernel 5) + ReLU + global max-pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH = 3e-3, 1e-4, 64
SAMPLES, MAX_EPOCHS = 600000, 100
K, F = 5, 8          # kernel size, number of filters
PAD = K // 2         # same padding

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
    d = X.shape[1]
    assert d == 64 and K == 5 and F == 8 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position normalisation
    mean = X.mean(axis=0).astype(np.float32)
    std  = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X - mean) / std).astype(np.float32)          # (n, d)

    # parameters
    conv_W = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    lin_W  = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    lin_b  = np.zeros(C, np.float32)

    params = [conv_W, conv_b, lin_W, lin_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    # pre-pad for convolution (zero padding)
    Xn_pad = np.pad(Xn, ((0,0), (PAD, PAD)), mode='constant')   # (n, d+2*PAD)

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = Xn_pad[idx]                     # (b, d+4)
            yy = y[idx]
            b = x.shape[0]

            # im2col: (b, d, K)
            windows = np.lib.stride_tricks.sliding_window_view(x, K, axis=1)   # (b, d, K)

            # forward
            conv_out = np.einsum('bdk,fk->bdf', windows, conv_W) + conv_b      # (b, d, F)
            relu_out = np.maximum(conv_out, 0)
            pool_idx = relu_out.argmax(axis=1)                                 # (b, F)
            pool_out = np.take_along_axis(relu_out, pool_idx[:, None, :], axis=1).squeeze(1)  # (b, F)
            logits = pool_out @ lin_W + lin_b                                  # (b, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            dlogits = probs / b                                                # (b, C)

            # linear gradients
            dlin_W = pool_out.T @ dlogits + L2 * lin_W
            dlin_b = dlogits.sum(axis=0)

            # pool gradient (scatter to max positions)
            dpool = np.zeros_like(relu_out)                                    # (b, d, F)
            dpool[np.arange(b)[:, None], pool_idx, np.arange(F)] = dlogits @ lin_W.T

            # ReLU gradient
            dconv_out = dpool * (conv_out > 0)

            # conv gradients
            dconv_W = np.einsum('bdk,bdf->fk', windows, dconv_out) / b + L2 * conv_W
            dconv_b = dconv_out.sum(axis=(0,1)) / b

            grads = [dconv_W, dconv_b, dlin_W, dlin_b]

            # Adam update
            t = epoch * (n // BATCH + 1) + s // BATCH + 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic "CON1" = 0x314E4F43
    out = struct.pack("<4i", 0x314E4F43, d, K, F, C)
    out += mean.tobytes() + std.tobytes()
    out += conv_W.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    out += lin_W.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x314E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 8 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int PAD = K / 2;
    long expected = 20 + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)F * K;
    const float *lin_W  = conv_b + F;
    const float *lin_b  = lin_W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float norm[64];
    float conv_out[64][8];
    float pool_out[8];
    float logits[2];
    int pool_idx[8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalise */
        for (int j = 0; j < d; j++)
            norm[j] = (xi[j] - mean[j]) / std[j];

        /* convolution with zero padding */
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    float val = (idx >= 0 && idx < d) ? norm[idx] : 0.0f;
                    sum += val * conv_W[(long)f * K + kk];
                }
                conv_out[t][f] = sum;
            }
        }

        /* ReLU + global max-pool */
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f; int maxi = 0;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t][f];
                if (v < 0) v = 0;
                if (v > maxv) { maxv = v; maxi = t; }
            }
            pool_out[f] = maxv;
            pool_idx[f] = maxi;   /* not used in inference, kept for symmetry */
        }

        /* linear layer */
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++)
                sum += pool_out[f] * lin_W[(long)f * C + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```