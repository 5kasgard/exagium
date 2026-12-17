```hypothesis
Family: label-conv1d. A tiny 1D CNN with 8 filters of kernel size 5, ReLU, global max pooling, and a dense layer to 2 classes. Input bytes are normalized per position (z-score). This captures local temporal anomalies (spikes, frequency changes) better than a linear model. If dev accuracy does not exceed label-linear by at least 1%, the family fails.
```
```python
"""label-conv1d: tiny 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score normalization -> 8 filters, kernel 5, stride 1, valid padding -> ReLU -> global max pooling -> dense to 2 classes.
Exported weights: magic 0x434F4E56, d, C, F, K; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_dense[F][C], b_dense[C]."""
import json, math, struct, sys

import numpy as np

F = 8          # number of filters
K = 5          # kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 200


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
    assert d == 64 and C == 2
    rng = np.random.default_rng(SEED)

    # per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)  # (N, d)

    # He initialization for ReLU
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_dense = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    t = 0

    for epoch in range(MAX_EPOCHS):
        if t >= max_steps:
            break
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            if t >= max_steps:
                break
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (B, d)
            yy = y[idx]              # (B,)
            B = x.shape[0]

            # forward
            # conv: (B, F, d-K+1)
            conv_out = np.zeros((B, F, d - K + 1), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, f, :] += x[:, k:k + d - K + 1] * W_conv[f, k]
                conv_out[:, f, :] += b_conv[f]
            relu_out = np.maximum(conv_out, 0)
            # max pooling: (B, F)
            pool_out = relu_out.max(axis=2)
            argmax_pos = relu_out.argmax(axis=2)  # (B, F)
            # dense: (B, C)
            logits = pool_out @ W_dense + b_dense

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B  # (B, C)

            # backward dense
            dW_dense = pool_out.T @ dlogits + L2 * W_dense
            db_dense = dlogits.sum(axis=0)
            dpool = dlogits @ W_dense.T  # (B, F)

            # backward max pooling
            drelu = np.zeros_like(relu_out)
            for f in range(F):
                drelu[np.arange(B), f, argmax_pos[:, f]] = dpool[:, f]

            # backward ReLU
            drelu[relu_out == 0] = 0

            # backward conv
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            for f in range(F):
                for k in range(K):
                    dW_conv[f, k] = np.sum(drelu[:, f, :] * x[:, k:k + d - K + 1]) + L2 * W_conv[f, k]
                db_conv[f] = np.sum(drelu[:, f, :])

            grads = [dW_conv, db_conv, dW_dense, db_dense]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, C, F, K
    header = struct.pack("<5i", 0x434F4E56, d, C, F, K)
    body = (mean.tobytes() + std.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_dense.astype("<f4").tobytes() + b_dense.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || d != 64 || F != 8 || K != 5) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (2 * d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + F * K;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(F * (d - K + 1) * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float *out_f = conv_out + f * (d - K + 1);
            for (int p = 0; p <= d - K; p++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += x_norm[p + kk] * wf[kk];
                }
                out_f[p] = sum > 0 ? sum : 0;
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f * (d - K + 1)];
            for (int p = 1; p <= d - K; p++) {
                float v = conv_out[f * (d - K + 1) + p];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * W_dense[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```