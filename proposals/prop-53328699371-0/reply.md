```hypothesis
Family: label-conv1l (single-layer CNN with 3x3 filters, ReLU, global average pooling, linear classifier).
Why: 8x8 digit images have local stroke patterns; a conv layer captures translation-invariant features with far fewer params than FC layers.
Failure signal: If dev accuracy < 0.975 or Ir/item > 20000, the model is too weak or too costly vs. label-gbdt (0.9791, 41743).
```
```python
"""label-conv1l: 1-layer CNN (3x3, 16 filters) + ReLU + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
N_FILTERS = 16
FILTER_SIZE = 3
LR = 1e-2
L2 = 1e-4
BATCH = 64
EPOCHS = 60
IN_H, IN_W = 8, 8
OUT_H = IN_H - FILTER_SIZE + 1  # 6
OUT_W = IN_W - FILTER_SIZE + 1  # 6
POOL_DIM = OUT_H * OUT_W        # 36
FEAT_DIM = N_FILTERS            # after global avg pool
N_CLASSES = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, fh, fw):
    """x: (n, h, w) -> (n, oh, ow, fh, fw)"""
    n, h, w = x.shape
    oh, ow = h - fh + 1, w - fw + 1
    col = np.lib.stride_tricks.as_strided(
        x, shape=(n, oh, ow, fh, fw),
        strides=(x.strides[0], x.strides[1], x.strides[2], x.strides[1], x.strides[2]),
        writeable=False
    )
    return col.reshape(n, oh * ow, fh * fw)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == IN_H * IN_W
    assert card["classes"] == N_CLASSES

    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, IN_H, IN_W).astype(np.float32)
    X = X / 16.0  # normalize 0..16 -> 0..1
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # He init for conv weights
    fan_in = FILTER_SIZE * FILTER_SIZE
    W_conv = (rng.normal(0, math.sqrt(2.0 / fan_in), (N_FILTERS, FILTER_SIZE, FILTER_SIZE)).astype(np.float32))
    b_conv = np.zeros(N_FILTERS, np.float32)
    # Linear classifier on pooled features
    W_fc = (rng.normal(0, math.sqrt(2.0 / FEAT_DIM), (FEAT_DIM, N_CLASSES)).astype(np.float32))
    b_fc = np.zeros(N_CLASSES, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    col = im2col(X, FILTER_SIZE, FILTER_SIZE)  # (n, 36, 9)
    col_t = col.transpose(0, 2, 1)  # (n, 9, 36)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_col = col[idx]           # (b, 36, 9)
            x_col_t = col_t[idx]       # (b, 9, 36)
            yy = y[idx]
            b = len(idx)

            # Forward
            # conv: (b, 36, 9) @ (9, f) -> (b, 36, f)
            conv_out = x_col @ W_conv.reshape(FILTER_SIZE * FILTER_SIZE, N_FILTERS) + b_conv  # (b, 36, f)
            relu_out = np.maximum(conv_out, 0)
            # global avg pool: (b, 36, f) -> (b, f)
            pooled = relu_out.mean(axis=1)
            logits = pooled @ W_fc + b_fc

            # Softmax + CE grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            probs /= b

            # Backward
            # dL/dW_fc = pooled.T @ probs
            dW_fc = pooled.T @ probs + L2 * W_fc
            db_fc = probs.sum(axis=0)

            # dL/dpooled = probs @ W_fc.T
            dpooled = probs @ W_fc.T  # (b, f)

            # dL/drelu = dpooled[:, None, :] / 36  (broadcast over 36 positions)
            drelu = dpooled[:, None, :] / POOL_DIM  # (b, 36, f)
            drelu[relu_out <= 0] = 0

            # dL/dW_conv = x_col_t @ drelu  -> (9, f)
            dW_conv = np.matmul(x_col_t.transpose(0, 2, 1), drelu).sum(axis=0) + L2 * W_conv.reshape(-1, N_FILTERS)
            db_conv = drelu.sum(axis=(0, 1))

            grads = [dW_conv.reshape(N_FILTERS, FILTER_SIZE, FILTER_SIZE), db_conv, dW_fc, db_fc]

            t += 1
            beta1, beta2 = 0.9, 0.999
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: magic, d_in, n_filters, fsize, n_classes, then flat arrays
    magic = 0x434E5631  # "CNV1"
    out = struct.pack("<5i", magic, IN_H * IN_W, N_FILTERS, FILTER_SIZE, N_CLASSES)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1l inference: ./infer weights.bin in.rec N
 * 1-layer CNN (3x3, 16 filters) + ReLU + global avg pool + linear. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_in = hd[1], n_filters = hd[2], fsize = hd[3], n_classes = hd[4];
    if (d_in != 64 || n_filters != 16 || fsize != 3 || n_classes != 10) {
        fprintf(stderr, "unexpected dims: d_in=%d n_filters=%d fsize=%d n_classes=%d\n",
                d_in, n_filters, fsize, n_classes);
        return 3;
    }
    const int IN_H = 8, IN_W = 8;
    const int OUT_H = IN_H - fsize + 1;  // 6
    const int OUT_W = IN_W - fsize + 1;  // 6
    const int POOL_DIM = OUT_H * OUT_W;  // 36
    const int FEAT_DIM = n_filters;      // 16

    long expected = 20L + 4L * ( (long)n_filters * fsize * fsize + n_filters
                               + (long)FEAT_DIM * n_classes + n_classes );
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *W_conv = p; p += n_filters * fsize * fsize;
    const float *b_conv = p; p += n_filters;
    const float *W_fc = p; p += (long)FEAT_DIM * n_classes;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float conv_out[OUT_H * OUT_W * 16];  // max 36*16 = 576
    float pooled[16];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d_in) { fprintf(stderr, "item %ld: %u bytes != %d\n", i, k, d_in); return 3; }

        // Normalize input to [0,1]
        float in_f[64];
        for (int j = 0; j < 64; j++) in_f[j] = xi[j] * (1.0f / 16.0f);

        // Convolution + ReLU
        // For each filter
        for (int f = 0; f < n_filters; f++) {
            const float *wf = W_conv + f * 9;  // 3x3 = 9
            float bf = b_conv[f];
            int idx = 0;
            for (int oh = 0; oh < OUT_H; oh++) {
                for (int ow = 0; ow < OUT_W; ow++) {
                    float sum = bf;
                    for (int fh = 0; fh < fsize; fh++) {
                        for (int fw = 0; fw < fsize; fw++) {
                            int ih = oh + fh;
                            int iw = ow + fw;
                            int in_idx = ih * IN_W + iw;
                            int w_idx = fh * fsize + fw;
                            sum += in_f[in_idx] * wf[w_idx];
                        }
                    }
                    conv_out[f * POOL_DIM + idx] = sum > 0.0f ? sum : 0.0f;
                    idx++;
                }
            }
        }

        // Global average pooling per filter
        for (int f = 0; f < n_filters; f++) {
            float sum = 0.0f;
            for (int pidx = 0; pidx < POOL_DIM; pidx++) {
                sum += conv_out[f * POOL_DIM + pidx];
            }
            pooled[f] = sum / POOL_DIM;
        }

        // Linear classifier
        for (int c = 0; c < n_classes; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < FEAT_DIM; f++) {
                sum += pooled[f] * W_fc[(long)f * n_classes + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < n_classes; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```