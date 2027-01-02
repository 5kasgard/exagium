```hypothesis
A tiny convolutional network (one 3x3 conv layer with 16 filters, ReLU, global average pooling, linear classifier) exploits the 8x8 spatial structure of optdigits. With ~300 parameters it should surpass the 0.9791 accuracy of label-gbdt at far lower CPU cost (~5k multiply-adds/item). Failure: dev accuracy ≤ 0.9791 or instruction count not substantially below 41743.
```

```python
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-2, 1e-4, 64, 50
K = 16  # number of conv filters
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(X):  # X: (B, 1, 8, 8) -> (B, 36, 9)
    patches = sliding_window_view(X, (3, 3), axis=(2, 3))  # (B, 1, 6, 6, 3, 3)
    return patches.reshape(X.shape[0], 36, 9)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # per-pixel normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std
    Xn = Xn.reshape(n, 1, 8, 8)  # (N, 1, 8, 8)

    # parameters
    conv_W = rng.normal(0, math.sqrt(2.0 / 9), size=(K, 9)).astype(np.float32)  # He init
    conv_b = np.zeros(K, np.float32)
    linear_W = rng.uniform(-1, 1, size=(K, C)).astype(np.float32) * math.sqrt(6.0 / (K + C))
    linear_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, linear_W, linear_b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx]          # (B, 1, 8, 8)
            yb = y[idx]           # (B,)
            B = len(yb)

            # forward
            patches = im2col(xb)                 # (B, 36, 9)
            conv_out = patches @ conv_W.T + conv_b  # (B, 36, K)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)       # (B, K)
            logits = pool_out @ linear_W + linear_b  # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # backward
            dlinear_W = pool_out.T @ dlogits + L2 * linear_W
            dlinear_b = dlogits.sum(axis=0)

            dpool = dlogits @ linear_W.T                 # (B, K)
            drelu = dpool[:, None, :] / 36.0             # (B, 36, K)
            drelu[relu_out <= 0] = 0

            dconv_W = np.sum(drelu.transpose(0, 2, 1) @ patches, axis=0) + L2 * conv_W  # (K, 9)
            dconv_b = np.sum(drelu, axis=(0, 1))

            grads = [dconv_W, dconv_b, dlinear_W, dlinear_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    header = struct.pack("<4i", MAGIC, K, d, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_W.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            linear_W.astype("<f4").tobytes() +
            linear_b.astype("<f4").tobytes())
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int K = hd[1], d = hd[2], C = hd[3];
    if (d != 64 || C != 10 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16 + 4L * (64 + 64 + 9 * K + K + 10 * K + 10);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + 64;
    const float *conv_W = std + 64;
    const float *conv_b = conv_W + 9 * K;
    const float *linear_W = conv_b + K;
    const float *linear_b = linear_W + 10 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *patches = malloc(36 * 9 * sizeof(float));
    float *conv_out = malloc(36 * K * sizeof(float));
    float *pool_out = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize and im2col
        for (int p = 0; p < 36; p++) {
            int row = p / 6, col = p % 6;
            for (int di = 0; di < 3; di++) {
                for (int dj = 0; dj < 3; dj++) {
                    int idx = (row + di) * 8 + (col + dj);
                    float val = (xi[idx] - mean[idx]) / std[idx];
                    patches[p * 9 + di * 3 + dj] = val;
                }
            }
        }

        // conv + bias
        for (int f = 0; f < K; f++) {
            for (int p = 0; p < 36; p++) {
                float sum = conv_b[f];
                for (int w = 0; w < 9; w++) sum += patches[p * 9 + w] * conv_W[f * 9 + w];
                conv_out[p * K + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0;
            for (int p = 0; p < 36; p++) sum += conv_out[p * K + f];
            pool_out[f] = sum / 36.0f;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < K; f++) sum += pool_out[f] * linear_W[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(patches); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```