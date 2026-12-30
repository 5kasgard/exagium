```hypothesis
Family: tinycnn1d (1D convolutional net with 16 filters, kernel 5, global average pooling, linear head).
Why: Anomalies are local patterns (spikes, level shifts, frequency changes) that convolutions capture better than linear per-position features. The model is tiny (~130 params) so inference is fast and memory small.
Failure: If dev accuracy <= 0.9695 (linear baseline) or instructions per item exceed 20k.
```

```python
"""tinycnn1d: 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score normalization -> 16 filters of size 5 (stride 1, padding 2) -> ReLU -> global average pooling -> linear (2 classes).
Exported weights: magic, d, F, K, mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][2], b_lin[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

F = 16          # number of filters
K = 5           # kernel size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x54434E31  # 'TCN1' in LE bytes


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

    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # per-position normalization (fixed, not learned)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std  # (n, d)

    # parameters
    rng = np.random.default_rng(SEED)
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # precompute im2col indices for speed
    pad = K // 2
    X_pad = np.pad(X_norm, ((0, 0), (pad, pad)), mode='constant')
    # shape (n, d, K)
    col = np.lib.stride_tricks.as_strided(
        X_pad, shape=(n, d, K), strides=(X_pad.strides[0], X_pad.strides[1], X_pad.strides[1])
    )

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_col = col[idx]          # (B, d, K)
            yy = y[idx]
            B = len(yy)

            # forward
            conv_out = np.einsum('bdk,fk->bdf', x_col, W_conv) + b_conv  # (B, d, F)
            h = np.maximum(conv_out, 0)
            h_pool = h.mean(axis=1)                     # (B, F)
            logits = h_pool @ W_lin + b_lin             # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # loss (cross-entropy + L2)
            # loss = -np.log(probs[np.arange(B), yy]).mean() + L2*(np.sum(W_conv**2) + np.sum(W_lin**2))

            # backward
            dlogits = probs
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B

            dW_lin = h_pool.T @ dlogits + 2 * L2 * W_lin
            db_lin = dlogits.sum(axis=0)

            dh_pool = dlogits @ W_lin.T                  # (B, F)
            dh = dh_pool[:, None, :] / d                 # (B, 1, F)
            dh[h <= 0] = 0                               # ReLU mask

            dW_conv = np.einsum('bdf,bdk->fk', dh, x_col) + 2 * L2 * W_conv
            db_conv = dh.sum(axis=(0, 1))

            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<4i", MAGIC, d, F, K))
        f.write(mean.astype("<f4").tobytes())
        f.write(std.astype("<f4").tobytes())
        f.write(W_conv.astype("<f4").tobytes())
        f.write(b_conv.astype("<f4").tobytes())
        f.write(W_lin.astype("<f4").tobytes())
        f.write(b_lin.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```

```c
/* tinycnn1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], F = (int)hd[2], K = (int)hd[3];
    if (d != 64 || F != 16 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + 4L * (2L * d + (long)F * K + F + (long)F * 2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_sum = malloc(F * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution with padding (pad=2)
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + (long)f * K;
            float bf = b_conv[f];
            for (int j = 0; j < d; j++) {
                float acc = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    acc += val * wf[kk];
                }
                conv_out[(long)j * F + f] = acc > 0.0f ? acc : 0.0f; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) pool_sum[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) pool_sum[f] += conv_out[(long)j * F + f];
        }
        for (int f = 0; f < F; f++) pool_sum[f] /= d;

        // linear layer
        float scores[2] = {b_lin[0], b_lin[1]};
        for (int f = 0; f < F; f++) {
            scores[0] += pool_sum[f] * W_lin[(long)f * 2 + 0];
            scores[1] += pool_sum[f] * W_lin[(long)f * 2 + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(pool_sum);
    return 0;
}
```