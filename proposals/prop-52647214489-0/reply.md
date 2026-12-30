```hypothesis
Family: label-tinycnn (1 conv layer + maxpool + linear).
Why: 8x8 digits have strong local spatial structure; weight sharing in 3x3 conv captures strokes efficiently with only ~1.4K params. Fast inference: ~1.5K multiply-adds per item, well below label-gbdt's 41K Ir/item.
Failure: If dev accuracy < 0.975 or inference cost > 20K Ir/item, the spatial prior doesn't transfer or implementation is too slow.
```
```python
"""label-tinycnn: Tiny CNN for 8x8 optdigits.
Architecture: Input 1x8x8 -> Conv(8 filters, 3x3, pad=1) -> ReLU -> MaxPool(2x2) -> Linear(128->10).
Deterministic training with fixed seed, Adam optimizer."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 50
L2 = 1e-4
N_FILTERS = 8
FILTER_SIZE = 3
POOL_SIZE = 2
N_CLASSES = 10
MAGIC = 0x54434E31  # 'TCN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]
    X = (X_bytes.astype(np.float32) / 16.0).reshape(N, 1, 8, 8)

    rng = np.random.default_rng(SEED)
    fan_in = 1 * FILTER_SIZE * FILTER_SIZE
    conv_W = rng.uniform(-1, 1, (N_FILTERS, 1, FILTER_SIZE, FILTER_SIZE)).astype(np.float32) * math.sqrt(6.0 / fan_in)
    conv_b = np.zeros(N_FILTERS, dtype=np.float32)
    fc_in = N_FILTERS * (8 // POOL_SIZE) * (8 // POOL_SIZE)
    fc_W = rng.uniform(-1, 1, (fc_in, N_CLASSES)).astype(np.float32) * math.sqrt(6.0 / fc_in)
    fc_b = np.zeros(N_CLASSES, dtype=np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            y_batch = y[idx]
            bs = len(idx)

            # Forward
            x_pad = np.pad(x, ((0,0),(0,0),(1,1),(1,1)), mode='constant')
            patches = np.lib.stride_tricks.sliding_window_view(x_pad, (1,3,3), axis=(1,2,3))
            patches = patches.reshape(bs, 8, 8, 9)
            conv_out = np.matmul(patches, conv_W.reshape(N_FILTERS, 9).T) + conv_b.reshape(1,1,1,N_FILTERS)
            conv_out = conv_out.transpose(0, 3, 1, 2)

            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.reshape(bs, N_FILTERS, 4, 2, 4, 2).max(axis=(3,5))
            flat = pool_out.reshape(bs, -1)
            logits = flat @ fc_W + fc_b

            # Loss grad
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), y_batch] -= 1.0
            grad_logits = probs / bs

            # Backward
            grad_fc_W = flat.T @ grad_logits + L2 * fc_W
            grad_fc_b = grad_logits.sum(axis=0)
            grad_flat = grad_logits @ fc_W.T

            grad_pool = grad_flat.reshape(bs, N_FILTERS, 4, 4)
            relu_reshaped = relu_out.reshape(bs, N_FILTERS, 4, 2, 4, 2)
            max_vals = relu_reshaped.max(axis=(3,5), keepdims=True)
            mask = (relu_reshaped == max_vals)
            count = mask.sum(axis=(3,5), keepdims=True)
            grad_pool_expanded = grad_pool.reshape(bs, N_FILTERS, 4, 1, 4, 1)
            grad_window = grad_pool_expanded * mask / count
            grad_relu = grad_window.reshape(bs, N_FILTERS, 8, 8)

            grad_conv = grad_relu * (conv_out > 0)
            grad_conv_t = grad_conv.transpose(0, 2, 3, 1)
            grad_conv_W = patches.reshape(-1, 9).T @ grad_conv_t.reshape(-1, N_FILTERS)
            grad_conv_W = grad_conv_W.T + L2 * conv_W.reshape(N_FILTERS, 9)
            grad_conv_W = grad_conv_W.reshape(N_FILTERS, 1, 3, 3)
            grad_conv_b = grad_conv.sum(axis=(0,2,3))

            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    out = struct.pack("<5i", MAGIC, N_FILTERS, FILTER_SIZE, POOL_SIZE, N_CLASSES)
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tinycnn inference: 1 conv layer + maxpool + linear for 8x8 digits.
 * ./infer weights.bin in.rec N -> writes N records (4-byte LE len + 1 byte class) to stdout. */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_filters = hd[1];
    int filter_size = hd[2];
    int pool_size = hd[3];
    int n_classes = hd[4];
    if (n_filters != 8 || filter_size != 3 || pool_size != 2 || n_classes != 10) {
        fprintf(stderr, "unexpected architecture params\n"); return 3;
    }
    int expected_floats = 8*9 + 8 + 128*10 + 10;
    if (nw != 20 + 4L * expected_floats) {
        fprintf(stderr, "bad weights size: got %ld, expected %d\n", nw, 20 + 4*expected_floats); return 3;
    }
    const float *weights = (const float *)(hd + 5);
    const float *conv_W = weights;
    const float *conv_b = conv_W + 8*9;
    const float *fc_W = conv_b + 8;
    const float *fc_b = fc_W + 128*10;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float input[8][8];
    float conv_out[8][8][8];
    float pool_out[8][4][4];
    float flat[128];
    float logits[10];

    for (long item = 0; item < N; item++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", item, k); return 3; }

        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 8; j++)
                input[i][j] = xi[i*8 + j] / 16.0f;

        for (int f = 0; f < 8; f++) {
            for (int i = 0; i < 8; i++) {
                for (int j = 0; j < 8; j++) {
                    float sum = conv_b[f];
                    for (int di = 0; di < 3; di++) {
                        for (int dj = 0; dj < 3; dj++) {
                            int ii = i + di - 1;
                            int jj = j + dj - 1;
                            if (ii >= 0 && ii < 8 && jj >= 0 && jj < 8) {
                                float w = conv_W[((f * 3 + di) * 3 + dj)];
                                sum += input[ii][jj] * w;
                            }
                        }
                    }
                    conv_out[f][i][j] = sum;
                }
            }
        }

        for (int f = 0; f < 8; f++) {
            for (int pi = 0; pi < 4; pi++) {
                for (int pj = 0; pj < 4; pj++) {
                    float maxv = -1e30f;
                    for (int di = 0; di < 2; di++) {
                        for (int dj = 0; dj < 2; dj++) {
                            int i = pi*2 + di;
                            int j = pj*2 + dj;
                            float v = conv_out[f][i][j];
                            if (v > 0 && v > maxv) maxv = v;
                        }
                    }
                    if (maxv < 0) maxv = 0.0f;
                    pool_out[f][pi][pj] = maxv;
                }
            }
        }

        int idx = 0;
        for (int f = 0; f < 8; f++)
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    flat[idx++] = pool_out[f][i][j];

        for (int c = 0; c < 10; c++) {
            float sum = fc_b[c];
            for (int i = 0; i < 128; i++)
                sum += flat[i] * fc_W[i*10 + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < 10; c++)
            if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```