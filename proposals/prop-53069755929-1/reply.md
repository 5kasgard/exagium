```hypothesis
Family: label-cnn1d (tiny 1D CNN with global max pooling)
Why: The anomaly types (spike, level shift, frequency change) are local or global temporal patterns that a linear per-byte model cannot capture. A 1-layer CNN with 8 filters of kernel 5 learns local motifs, global max pooling aggregates them, and a linear head classifies. It adds only ~2k parameters and ~3k FLOPs/item, so it should beat label-linear accuracy at similar CPU cost.
Failure sign: Dev accuracy <= label-linear (≈0.95) or instructions/item > 2× label-linear.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(1, H, K, padding=same) -> ReLU -> GlobalMaxPool -> Linear(H, C).
Exported weights: magic 0x434E4E31, d, H, K, C; float32 mean[d], std[d], conv_w[H*K], conv_b[H], lin_w[C*H], lin_b[C]."""
import json, math, struct, sys

import numpy as np

H = 8          # number of filters
K = 5          # kernel size (odd)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 20
PAD = K // 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, k):  # x: (n, d, 1) -> (n*d, k)
    n, d, _ = x.shape
    x_pad = np.pad(x, ((0,0),(PAD,PAD),(0,0)), mode='constant')
    cols = np.lib.stride_tricks.as_strided(
        x_pad, shape=(n, d, k), strides=(x_pad.strides[0], x_pad.strides[1], x_pad.strides[1]),
        writeable=False
    )
    return cols.reshape(-1, k)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position z-score on full training set
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)[:, :, None]  # (n, d, 1)

    # parameters
    conv_w = (rng.uniform(-1, 1, (H, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    lin_w = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d, 1)
            yy = y[idx]          # (b,)

            # forward
            col = im2col(x, K)                   # (b*d, K)
            conv_out = col @ conv_w.T + conv_b   # (b*d, H)
            conv_out = conv_out.reshape(-1, d, H)
            relu = np.maximum(conv_out, 0)
            pool_idx = relu.argmax(axis=1)       # (b, H)
            pooled = relu[np.arange(len(yy))[:, None], pool_idx, np.arange(H)]  # (b, H)
            logits = pooled @ lin_w.T + lin_b    # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            probs /= len(yy)

            # backward
            d_lin_w = probs.T @ pooled + L2 * lin_w
            d_lin_b = probs.sum(axis=0)
            d_pooled = probs @ lin_w               # (b, H)

            # max-pool backward
            d_relu = np.zeros_like(relu)
            d_relu[np.arange(len(yy))[:, None], pool_idx, np.arange(H)] = d_pooled
            # ReLU backward
            d_conv = d_relu * (conv_out > 0)

            # conv backward
            d_conv_flat = d_conv.reshape(-1, H)
            d_conv_w = d_conv_flat.T @ col + L2 * conv_w
            d_conv_b = d_conv_flat.sum(axis=0)

            grads = [d_conv_w, d_conv_b, d_lin_w, d_lin_b]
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
    header = struct.pack("<5i", magic, d, H, K, C)
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0/1). */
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
    int d = hd[1], H = hd[2], K = hd[3], C = hd[4];
    int PAD = K / 2;
    long expected = 20L + 4L * (2L*d + (long)H*K + H + (long)C*H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)H * K;
    const float *lin_w  = conv_b + H;
    const float *lin_b  = lin_w  + (long)C * H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *col = malloc(sizeof(float) * K);
    float *conv_out = malloc(sizeof(float) * H);
    float *pooled = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // init pooled to -inf
        for (int h = 0; h < H; h++) pooled[h] = -1e30f;

        // convolution + ReLU + global max pool in one pass
        for (int t = 0; t < d; t++) {
            // build im2col column for position t
            for (int kk = 0; kk < K; kk++) {
                int idx = t + kk - PAD;
                if (idx >= 0 && idx < d) {
                    float val = (xi[idx] - mean[idx]) / std[idx];
                    col[kk] = val;
                } else {
                    col[kk] = 0.0f;
                }
            }
            // compute conv_out for all filters at this position
            for (int h = 0; h < H; h++) {
                float acc = conv_b[h];
                const float *w = conv_w + (long)h * K;
                for (int kk = 0; kk < K; kk++) acc += col[kk] * w[kk];
                conv_out[h] = acc > 0.0f ? acc : 0.0f;  // ReLU
                if (conv_out[h] > pooled[h]) pooled[h] = conv_out[h];
            }
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            const float *w = lin_w + (long)c * H;
            for (int h = 0; h < H; h++) acc += pooled[h] * w[h];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```