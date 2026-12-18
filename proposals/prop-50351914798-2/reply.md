```hypothesis
Family: label-conv1d. A 1D convolutional layer with global average pooling captures local temporal patterns (spikes, frequency changes) better than per-position linear weights. With 16 filters of kernel 5, it adds ~130 params, inference ~16*5*64 ≈ 5k FLOPs per item. If dev accuracy does not exceed label-linear by >0.5%, the hypothesis fails.
```

```python
"""label-conv1d: 1D convolution + global average pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
F = 16          # number of filters
K = 5           # kernel size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-position normalization (ordinal)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)   # (n, d)

    # Initialize parameters
    # conv_w: (F, K)
    conv_w = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # out_w: (F, C)
    out_w = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    out_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, out_w, out_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]                 # (b, d)
            yy = y[idx]                     # (b,)

            # Forward
            # conv_out: (b, F, d-K+1)
            conv_out = np.zeros((len(idx), F, d - K + 1), np.float32)
            for f in range(F):
                for t_pos in range(d - K + 1):
                    conv_out[:, f, t_pos] = np.dot(x[:, t_pos:t_pos+K], conv_w[f]) + conv_b[f]
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.mean(axis=2)               # (b, F)
            scores = pooled @ out_w + out_b              # (b, C)

            # Softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            dscores = (probs / len(yy)).astype(np.float32)   # (b, C)

            # Backward
            dout_w = pooled.T @ dscores + L2 * out_w
            dout_b = dscores.sum(axis=0)
            dpooled = dscores @ out_w.T                    # (b, F)

            # drelu = dpooled / (d-K+1) * (conv_out > 0)
            drelu = (dpooled[:, :, None] / (d - K + 1)) * (conv_out > 0)   # (b, F, d-K+1)

            dconv_w = np.zeros_like(conv_w)
            for f in range(F):
                for t_pos in range(d - K + 1):
                    dconv_w[f] += (drelu[:, f, t_pos, None] * x[:, t_pos:t_pos+K]).sum(axis=0)
            dconv_b = drelu.sum(axis=(0, 2))

            grads = [dconv_w, dconv_b, dout_w, dout_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x434F4E56 ("CONV")
    header = struct.pack("<5I", 0x434F4E56, d, F, K, C)
    payload = b""
    payload += mean.astype("<f4").tobytes()
    payload += std.astype("<f4").tobytes()
    payload += conv_w.astype("<f4").tobytes()
    payload += conv_b.astype("<f4").tobytes()
    payload += out_w.astype("<f4").tobytes()
    payload += out_b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + payload)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + (long)(2*d + F*K + F + F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *out_w = conv_b + F;
    const float *out_b = out_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float pooled[16];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU + global average pooling
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            float sum_pool = 0.0f;
            for (int t = 0; t < out_len; t++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    acc += norm[t + kk] * conv_w[(long)f * K + kk];
                }
                if (acc > 0.0f) sum_pool += acc;
            }
            pooled[f] = sum_pool / out_len;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sc = out_b[c];
            for (int f = 0; f < F; f++) {
                sc += pooled[f] * out_w[(long)f * C + c];
            }
            scores[c] = sc;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```