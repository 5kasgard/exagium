```hypothesis
Family "anocnn": tiny 1D CNN with per-position normalization, 16 filters of kernel 5, ReLU, global max pooling, and a 2-class linear head. Anomalies (spikes, level shifts, frequency changes) are local temporal patterns that convolutions detect better than linear models. The model is extremely small (~1k weights) so inference cost should be a few thousand instructions per item. If dev accuracy does not exceed 0.97, the convolutional inductive bias is not helping on this task.
```

```python
"""anocnn: tiny 1D CNN for anomaly detection on 64-sample windows.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy+stdlib only."""
import json, math, struct, sys

import numpy as np

SEED = 1
F = 16          # number of filters
K = 5           # kernel size
PAD = (K - 1) // 2
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
IN_LEN = 64
CLASSES = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel_size, pad):
    """x: (N, 1, L) -> (N, L, kernel_size) with zero padding."""
    N, _, L = x.shape
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, (1, kernel_size), axis=(1,2))
    # cols shape: (N, 1, L, 1, kernel_size) -> (N, L, kernel_size)
    return cols.reshape(N, L, kernel_size)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == IN_LEN
    assert card["classes"] == CLASSES

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, IN_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position normalization
    rng = np.random.default_rng(SEED)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)[:, None, :]  # (n, 1, 64)

    # initialize weights
    conv_w = (rng.normal(0, math.sqrt(2.0 / (1 * K)), (F, 1, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (CLASSES, F)).astype(np.float32))
    lin_b = np.zeros(CLASSES, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    adam_m = [np.zeros_like(p) for p in params]
    adam_v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_norm[idx]           # (b, 1, 64)
            yb = y[idx]                # (b,)
            b = xb.shape[0]

            # forward
            col = im2col(xb, K, PAD)   # (b, 64, K)
            conv_out = col @ conv_w.reshape(K, F) + conv_b   # (b, 64, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)                  # (b, F)
            logits = pool_out @ lin_w.T + lin_b              # (b, 2)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yb] -= 1.0
            probs /= b

            # backward
            # dlogits = probs
            d_pool = probs @ lin_w                           # (b, F)
            d_relu = d_pool[:, None, :] * (conv_out > 0)     # (b, 64, F)
            d_conv_w = col.transpose(0, 2, 1).reshape(b*64, K).T @ d_relu.reshape(b*64, F)  # (K, F)
            d_conv_w = d_conv_w.T.reshape(F, 1, K)
            d_conv_b = d_relu.sum(axis=(0,1))
            d_lin_w = probs.T @ pool_out
            d_lin_b = probs.sum(axis=0)

            grads = [d_conv_w + L2 * conv_w, d_conv_b, d_lin_w + L2 * lin_w, d_lin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = adam_m[i], adam_v[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    magic = 0x414E4F43  # "ANOC"
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<Iiiii", magic, F, K, PAD, IN_LEN))
        f.write(mean.astype("<f4").tobytes())
        f.write(std.astype("<f4").tobytes())
        f.write(conv_w.astype("<f4").tobytes())
        f.write(conv_b.astype("<f4").tobytes())
        f.write(lin_w.astype("<f4").tobytes())
        f.write(lin_b.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* anocnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x414E4F43) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hdr = (int32_t*)(wb + 4);
    int F = hdr[0], K = hdr[1], PAD = hdr[2], IN_LEN = hdr[3];
    if (F != 16 || K != 5 || PAD != 2 || IN_LEN != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }

    float *mean = (float*)(hdr + 4);
    float *std = mean + 64;
    float *conv_w = std + 64;
    float *conv_b = conv_w + F * K;
    float *lin_w = conv_b + F;
    float *lin_b = lin_w + 2 * F;

    size_t expected = 4 + 4*4 + 64*4*2 + F*K*4 + F*4 + 2*F*4 + 2*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float in_f[64];
    float conv_out[64][16];
    float pool_out[16];
    float scores[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize
        for (int j = 0; j < 64; j++) {
            in_f[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *kw = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < 64; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - PAD + kk;
                    if (idx >= 0 && idx < 64) sum += in_f[idx] * kw[kk];
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[0][f];
            for (int t = 1; t < 64; t++) if (conv_out[t][f] > mx) mx = conv_out[t][f];
            pool_out[f] = mx;
        }

        // linear
        scores[0] = lin_b[0];
        scores[1] = lin_b[1];
        for (int f = 0; f < F; f++) {
            scores[0] += pool_out[f] * lin_w[f];
            scores[1] += pool_out[f] * lin_w[F + f];
        }

        out_byte = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```