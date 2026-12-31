```hypothesis
Family: label-cnn1d. A 1D convolutional layer (16 filters, width 5) with global max-pooling and a linear head.
Why: anomalies are local temporal patterns (spike, level shift, frequency change) that convolutions detect translation-invariantly.
Failure: dev accuracy ≤ label-linear or inference cost per item ≥ 2× label-linear.
```
```python
"""label-cnn1d: 1D CNN with global max-pooling for fixed-size byte windows.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

K = 16          # number of filters
F = 5           # filter width
SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # per-position z-score lookup table
    lut = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        lut[j] = ((np.arange(256, dtype=np.float64) - mu) / sd).astype(np.float32)

    # normalized training data
    Xn = lut[np.arange(d), X.T].T  # (n, d)
    n = Xn.shape[0]
    L = d - F + 1

    # parameters
    conv_w = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_w = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Adam
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)

            # im2col
            x_col = np.lib.stride_tricks.sliding_window_view(x, F, axis=1)  # (b, L, F)
            # conv
            conv_out = np.einsum("blf,kf->blk", x_col, conv_w) + conv_b      # (b, L, K)
            relu = np.maximum(conv_out, 0)
            pool = relu.max(axis=1)                                          # (b, K)
            logits = pool @ fc_w + fc_b                                      # (b, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            probs /= len(yy)                                                 # (b, C)

            # gradients
            g_fc_w = pool.T @ probs + L2 * fc_w
            g_fc_b = probs.sum(axis=0)
            g_pool = probs @ fc_w.T                                          # (b, K)

            # max-pooling backprop: gradient only to max positions
            max_mask = (relu == pool[:, None, :])                            # (b, L, K)
            g_relu = max_mask * g_pool[:, None, :]                           # (b, L, K)

            # conv backprop
            g_conv_w = np.einsum("blf,blk->kf", x_col, g_relu) + L2 * conv_w
            g_conv_b = g_relu.sum(axis=(0, 1))

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights
    magic = 0x314E4E43  # '1NNC'
    header = struct.pack("<5i", magic, d, K, F, C)
    body = (
        lut.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    int L = d - F + 1;
    long expected = 20L + 4L * ((long)d * 256 + (long)K * F + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *lut = (const float *)(hd + 5);
    const float *conv_w = lut + (long)d * 256;
    const float *conv_b = conv_w + (long)K * F;
    const float *fc_w = conv_b + K;
    const float *fc_b = fc_w + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *pool = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // lookup normalization
        for (int j = 0; j < d; j++) xn[j] = lut[(long)j * 256 + xi[j]];

        // conv + ReLU + global max-pool
        for (int u = 0; u < K; u++) {
            float maxv = -1e30f;
            for (int p = 0; p < L; p++) {
                float sum = conv_b[u];
                for (int f = 0; f < F; f++) sum += xn[p + f] * conv_w[(long)u * F + f];
                if (sum > maxv) maxv = sum;
            }
            pool[u] = maxv > 0.0f ? maxv : 0.0f;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int u = 0; u < K; u++) sum += pool[u] * fc_w[(long)u * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```