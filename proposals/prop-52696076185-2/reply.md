```hypothesis
Family: label-cnn1d (1D convolutional network with global max pooling).  
Why: The anomalies are local temporal patterns (spike, level shift, frequency change) in 64-sample windows. A small 1D CNN can learn translation-invariant detectors for these patterns, while a linear model on per-sample features cannot capture local interactions. The model has few parameters (≈1k) and inference is fast (≈50k cycles/item).  
Failure sign: Dev accuracy ≤ label-linear (≈0.95) or instructions/item > 100k.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte sequences.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(F filters, kernel K, stride 1, valid) -> ReLU -> GlobalMaxPool -> Linear(C).
Exported weights: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C].
Hyperparameters: F=16, K=5, LR=3e-3, L2=1e-4, BATCH=64, EPOCHS=100, SEED=1.
"""
import json, math, struct, sys

import numpy as np

F = 16          # number of filters
K = 5           # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kernel):
    """x: (batch, 1, L_in) -> (batch * L_out, kernel)"""
    batch, _, L_in = x.shape
    L_out = L_in - kernel + 1
    # strides: (batch_stride, channel_stride, width_stride)
    # x.strides = (L_in*4, L_in*4, 4) for float32
    col = np.lib.stride_tricks.as_strided(
        x, shape=(batch, L_out, kernel), strides=(x.strides[0], x.strides[2], x.strides[2])
    )
    return col.reshape(-1, kernel)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # per-position z-scoring
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std   # (n, d)
    X_norm = X_norm[:, None, :]                    # (n, 1, d)

    n = X_norm.shape[0]
    L_out = d - K + 1

    # initialize weights
    # He initialization for ReLU
    W_conv = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    b_fc = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]           # (b, 1, d)
            yy = y[idx]               # (b,)
            bsize = len(idx)

            # forward
            col = im2col(x, K)        # (b*L_out, K)
            conv = col @ W_conv.T + b_conv   # (b*L_out, F)
            conv = conv.reshape(bsize, L_out, F).transpose(0, 2, 1)  # (b, F, L_out)
            relu = np.maximum(conv, 0)
            # global max pooling with argmax
            pool = np.max(relu, axis=2)          # (b, F)
            argmax = np.argmax(relu, axis=2)     # (b, F)
            logits = pool @ W_fc + b_fc          # (b, C)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsize), yy] -= 1.0
            dlogits = probs / bsize               # (b, C)

            # backward
            dW_fc = pool.T @ dlogits + L2 * W_fc
            db_fc = dlogits.sum(axis=0)
            dpool = dlogits @ W_fc.T              # (b, F)

            # max pooling gradient
            drelu = np.zeros_like(relu)
            drelu[np.arange(bsize)[:, None], np.arange(F), argmax] = dpool

            # ReLU gradient
            dconv = drelu * (conv > 0)            # (b, F, L_out)

            # convolution gradient
            dconv_flat = dconv.transpose(0, 2, 1).reshape(-1, F)   # (b*L_out, F)
            dW_conv = dconv_flat.T @ col + L2 * W_conv
            db_conv = dconv_flat.sum(axis=0)

            grads = [dW_conv, db_conv, dW_fc, db_fc]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer.c: ./infer weights.bin in.rec N
 * 1D CNN with global max pooling. Input record: d bytes (d=64). Output: 1 byte class.
 * Weights format: magic 0x434E4E31, int32 d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C].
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F <= 0 || K <= 0 || C != 2) { fprintf(stderr, "bad architecture\n"); return 3; }
    int L_out = d - K + 1;

    long expected = 20L + (long)d * 2 * 4 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_buf = malloc(sizeof(float) * F * L_out);
    float *pool_buf = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    int *argmax_buf = malloc(sizeof(int) * F);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        float x_norm[64];
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + (long)f * K;
            float bf = b_conv[f];
            float max_val = -1e30f;
            int max_idx = 0;
            for (int t = 0; t < L_out; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    sum += x_norm[t + kk] * wf[kk];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                conv_buf[(long)f * L_out + t] = relu;
                if (relu > max_val) {
                    max_val = relu;
                    max_idx = t;
                }
            }
            pool_buf[f] = max_val;
            argmax_buf[f] = max_idx;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) {
                sum += pool_buf[f] * W_fc[(long)f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_buf); free(pool_buf); free(logits); free(argmax_buf);
    return 0;
}
```