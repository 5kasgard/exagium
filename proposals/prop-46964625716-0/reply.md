```hypothesis
Family: label-conv1 (tiny 1-layer CNN). The 8x8 digit grid has strong 2D spatial structure that linear models ignore. A single conv layer (4 filters, 3x3, stride 1) + ReLU + global average pooling + linear classifier has only ~90 params. It should beat label-linear (0.9613) by capturing local patterns (strokes, corners) while keeping inference fast (~1500 ops vs linear's 640). Failure: dev accuracy ≤ 0.9613 or Ir/item > 15000.
```

```python
"""label-conv1: tiny 1-layer CNN for 8x8 digit images.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: 4 filters 3x3, ReLU, global avg pool, linear to 10 classes.
Deterministic (seed=1), single thread, numpy only."""
import json, struct, sys, math

import numpy as np

SEED = 1
LR = 0.05
EPOCHS = 50
BATCH = 64
N_FILTERS = 4
FILTER_SIZE = 3
IN_H, IN_W = 8, 8
OUT_H = IN_H - FILTER_SIZE + 1  # 6
OUT_W = IN_W - FILTER_SIZE + 1  # 6
CLASSES = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, fh, fw):
    """x: (N, H, W) -> (N, OH*OW, fh*fw)"""
    N, H, W = x.shape
    OH, OW = H - fh + 1, W - fw + 1
    cols = np.zeros((N, OH * OW, fh * fw), dtype=np.float32)
    for i in range(OH):
        for j in range(OW):
            patch = x[:, i:i+fh, j:j+fw].reshape(N, -1)
            cols[:, i*OW + j, :] = patch
    return cols


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 8, 8).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    # Normalize pixels to [0,1]
    X = X / 16.0

    rng = np.random.default_rng(SEED)
    # He init for conv
    fan_in = FILTER_SIZE * FILTER_SIZE
    W_conv = rng.normal(0, math.sqrt(2.0 / fan_in), (N_FILTERS, FILTER_SIZE, FILTER_SIZE)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    # Xavier init for fc (input dim = N_FILTERS after global avg pool)
    W_fc = rng.normal(0, math.sqrt(2.0 / (N_FILTERS + CLASSES)), (N_FILTERS, CLASSES)).astype(np.float32)
    b_fc = np.zeros(CLASSES, np.float32)

    # Adam state
    params = [W_conv, b_conv, W_fc, b_fc]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Precompute im2col indices for speed
    col = im2col(X, FILTER_SIZE, FILTER_SIZE)  # (N, 36, 9)
    col_flat = col.reshape(-1, 9)  # (N*36, 9)

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, 8, 8)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward
            # Conv: (B, 36, 9) @ (9, 4) -> (B, 36, 4) + bias
            col_b = col[idx].reshape(B, 36, 9)  # (B, 36, 9)
            Wc = W_conv.reshape(N_FILTERS, 9).T  # (9, 4)
            conv_out = col_b @ Wc + b_conv  # (B, 36, 4)
            relu_out = np.maximum(conv_out, 0)
            # Global avg pool: (B, 4)
            pool_out = relu_out.mean(axis=1)
            # FC
            logits = pool_out @ W_fc + b_fc  # (B, 10)

            # Softmax + cross-entropy grad
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B  # (B, 10)

            # Backprop
            # dL/dW_fc = pool_out.T @ probs  (4, 10)
            # dL/db_fc = probs.sum(0)
            # dL/dpool = probs @ W_fc.T  (B, 4)
            dW_fc = pool_out.T @ probs
            db_fc = probs.sum(axis=0)
            dpool = probs @ W_fc.T  # (B, 4)

            # dL/drelu = dpool expanded to (B, 36, 4) / 36
            drelu = dpool[:, None, :] / 36.0  # (B, 1, 4) -> broadcast to (B, 36, 4)
            drelu = drelu * (relu_out > 0)  # ReLU grad

            # dL/dW_conv = col_b.transpose(0,2,1) @ drelu summed over batch
            # col_b: (B, 36, 9), drelu: (B, 36, 4) -> (9, 4)
            dW_conv = np.sum(col_b.transpose(0, 2, 1) @ drelu, axis=0).T  # (4, 9)
            db_conv = np.sum(drelu, axis=(0, 1))

            grads = [dW_conv.reshape(N_FILTERS, FILTER_SIZE, FILTER_SIZE), db_conv, dW_fc, db_fc]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                ms[i] = beta1 * ms[i] + (1 - beta1) * gr
                vs[i] = beta2 * vs[i] + (1 - beta2) * (gr * gr)
                m_hat = ms[i] / (1 - beta1 ** t)
                v_hat = vs[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights: magic, dims, then all float32 little-endian
    # Order: W_conv (4,3,3), b_conv (4), W_fc (4,10), b_fc (10)
    magic = 0x434E5631  # "CNV1"
    out = struct.pack("<5i", magic, N_FILTERS, FILTER_SIZE, IN_H, CLASSES)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1 inference: ./infer weights.bin in.rec N
 * Tiny CNN: 4 filters 3x3, ReLU, global avg pool, linear 4->10.
 * Input record: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9. */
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
    int n_filters = hd[1], fsize = hd[2], in_h = hd[3], classes = hd[4];
    if (n_filters != 4 || fsize != 3 || in_h != 8 || classes != 10) {
        fprintf(stderr, "bad dims\n"); return 3;
    }
    int out_h = in_h - fsize + 1;  // 6
    int out_w = out_h;
    int pool_size = out_h * out_w; // 36
    long expected = 20 + (long)n_filters * fsize * fsize * 4 + n_filters * 4
                    + (long)n_filters * classes * 4 + classes * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *W_conv = p; p += n_filters * fsize * fsize;
    const float *b_conv = p; p += n_filters;
    const float *W_fc = p; p += n_filters * classes;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float conv_out[4][36];   // [filter][pos]
    float pool_out[4];
    float logits[10];
    unsigned char img[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memcpy(img, xi, 64);

        // Conv + ReLU
        for (int f = 0; f < n_filters; f++) {
            const float *wf = W_conv + f * 9;
            float bf = b_conv[f];
            for (int oh = 0; oh < out_h; oh++) {
                for (int ow = 0; ow < out_w; ow++) {
                    float sum = bf;
                    for (int fh = 0; fh < 3; fh++) {
                        for (int fw = 0; fw < 3; fw++) {
                            int ih = oh + fh;
                            int iw = ow + fw;
                            float pix = img[ih * 8 + iw] / 16.0f;
                            sum += pix * wf[fh * 3 + fw];
                        }
                    }
                    conv_out[f][oh * out_w + ow] = sum > 0.0f ? sum : 0.0f;
                }
            }
        }

        // Global average pool
        for (int f = 0; f < n_filters; f++) {
            float sum = 0.0f;
            for (int p = 0; p < pool_size; p++) sum += conv_out[f][p];
            pool_out[f] = sum / pool_size;
        }

        // FC
        for (int c = 0; c < classes; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < n_filters; f++) sum += pool_out[f] * W_fc[f * classes + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```