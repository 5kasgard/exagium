```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear). The 8x8 digit pixels have local spatial structure; a tiny 1D conv (8 filters, kernel 3) over row-major pixels can capture stroke fragments. Global max pooling gives translation invariance with only ~150 parameters. Expect dev accuracy >0.97 (beating label-linear's 0.9613) at ~2x linear's instruction cost. Failure: accuracy ≤0.965 or cost >15k Ir/item.
```
```python
"""label-cnn1d: 1D conv (8 filters, kernel 3) + global max pool + linear on 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
NUM_FILTERS = 8
KERNEL_SIZE = 3
POOL_LENGTH = 64 - KERNEL_SIZE + 1  # 62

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
    n, d = X.shape
    C = card["classes"]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-pixel mean/std for z-scoring (store in weights for inference)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)  # (n, 64)

    # Parameters
    # conv_weight: (NUM_FILTERS, KERNEL_SIZE)
    # conv_bias: (NUM_FILTERS,)
    # dense_weight: (NUM_FILTERS, C)
    # dense_bias: (C,)
    scale = math.sqrt(6.0 / KERNEL_SIZE)
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * scale).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    scale2 = math.sqrt(6.0 / NUM_FILTERS)
    dense_w = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * scale2).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Training loop
    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]                 # (b, 64)
            yy = y[idx]                     # (b,)
            bsz = x.shape[0]

            # Forward: conv1d valid
            conv_out = np.zeros((bsz, POOL_LENGTH, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                for p in range(POOL_LENGTH):
                    conv_out[:, p, f] = conv_b[f] + np.dot(x[:, p:p+KERNEL_SIZE], conv_w[f])
            relu_out = np.maximum(conv_out, 0)

            # Global max pooling (store argmax for backward)
            pooled = np.zeros((bsz, NUM_FILTERS), np.float32)
            argmax_pos = np.zeros((bsz, NUM_FILTERS), np.int32)
            for f in range(NUM_FILTERS):
                argmax_pos[:, f] = relu_out[:, :, f].argmax(axis=1)
                pooled[np.arange(bsz), f] = relu_out[np.arange(bsz), argmax_pos[:, f], f]

            # Linear
            logits = pooled @ dense_w + dense_b  # (bsz, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            probs /= bsz  # (bsz, C)

            # Backward
            # dense
            grad_dense_w = pooled.T @ probs + L2 * dense_w
            grad_dense_b = probs.sum(axis=0)
            dpooled = probs @ dense_w.T  # (bsz, NUM_FILTERS)

            # max pooling: gradient only at argmax positions
            drelu = np.zeros_like(relu_out)
            for f in range(NUM_FILTERS):
                drelu[np.arange(bsz), argmax_pos[:, f], f] = dpooled[:, f]

            # ReLU
            dconv = drelu * (conv_out > 0)

            # conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                grad_conv_b[f] = dconv[:, :, f].sum()
                for k in range(KERNEL_SIZE):
                    grad_conv_w[f, k] = np.dot(dconv[:, :, f], x[:, k:k+POOL_LENGTH]) + L2 * conv_w[f, k]

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, NUM_FILTERS, KERNEL_SIZE, C, mean[64], std[64], conv_w, conv_b, dense_w, dense_b
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (uint8 pixels). Output record: 1 byte class (0..9). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], NF = hd[2], KS = hd[3], C = hd[4];
    if (d != 64 || NF != 8 || KS != 3 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int PL = d - KS + 1;  // 62
    long expected = 20 + 4L * (d + d + NF * KS + NF + NF * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + NF * KS;
    const float *dense_w = conv_b + NF;
    const float *dense_b = dense_w + NF * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xnorm[64];
    float conv_out[8][62];
    float pooled[8];
    float scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];
        // conv1d valid
        for (int f = 0; f < NF; f++) {
            for (int p = 0; p < PL; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < KS; kk++) sum += xnorm[p + kk] * conv_w[f * KS + kk];
                conv_out[f][p] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // global max pooling
        for (int f = 0; f < NF; f++) {
            float maxv = conv_out[f][0];
            for (int p = 1; p < PL; p++) if (conv_out[f][p] > maxv) maxv = conv_out[f][p];
            pooled[f] = maxv;
        }
        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < NF; f++) sum += pooled[f] * dense_w[f * C + c];
            scores[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```