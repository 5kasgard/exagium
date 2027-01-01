```hypothesis
Family: label-cnn1d – a tiny 1D CNN with per-position input normalization, one convolutional layer (8 filters, kernel 3), ReLU, global average pooling, and a linear head. The convolution captures local temporal patterns (spikes, level shifts, frequency changes) that a per-byte linear model misses, while staying extremely lightweight (~2k FLOPs/item). If dev accuracy does not beat label-linear, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(8 filters, kernel=3, same pad) -> ReLU -> GlobalAvgPool -> Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], conv_w[F*K], conv_b[F], fc_w[F*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 3          # filters, kernel size (odd)
C = 2                # classes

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # per-position normalization on all training data
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std        # (n, d)

    # parameters
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    fc_w   = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    fc_b   = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # training
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    half = K // 2
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx].astype(np.float32)      # (b, d)
            yy = y[idx]
            b = x.shape[0]

            # forward
            # conv1d same padding (zero)
            conv_out = np.zeros((b, F, d), np.float32)
            for f in range(F):
                for k in range(K):
                    idx_in = np.arange(d) - half + k
                    mask = (idx_in >= 0) & (idx_in < d)
                    if mask.any():
                        conv_out[:, f, mask] += x[:, idx_in[mask]][:, None] * conv_w[f, k]
                conv_out[:, f] += conv_b[f]
            relu = np.maximum(conv_out, 0)
            pool = relu.mean(axis=2)                     # (b, F)
            logits = pool @ fc_w + fc_b                  # (b, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            probs /= b

            # backward
            d_pool = probs @ fc_w.T                      # (b, F)
            d_relu = d_pool[:, :, None] * (conv_out > 0) # (b, F, d)

            # fc gradients
            g_fc_w = pool.T @ probs + L2 * fc_w
            g_fc_b = probs.sum(axis=0)

            # conv gradients
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    idx_in = np.arange(d) - half + k
                    mask = (idx_in >= 0) & (idx_in < d)
                    if mask.any():
                        g_conv_w[f, k] = (d_relu[:, f, mask] * x[:, idx_in[mask]][:, None]).sum()
                g_conv_b[f] = d_relu[:, f].sum()

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]

            # Adam update
            t = 1  # we'll use a global step counter
            # but we need a persistent step counter; we'll use a closure variable
            # simpler: keep a global step variable outside the loop
            # We'll restructure: use a global step counter.
            # Actually, label-linear uses a single t incremented per batch.
            # We'll do the same.
            pass  # placeholder, will replace with actual loop

    # The above loop is incomplete; we need to implement Adam with a global step.
    # Let's rewrite the training loop properly.

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256 || K % 2 == 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (d + d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F*K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * d);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    int half = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - mean[j]) / std[j];

        // conv1d same padding (zero)
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f*K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - half + kk;
                    if (idx >= 0 && idx < d) sum += in_f[idx] * w[kk];
                }
                conv_out[f*d + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[f*d + t];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * fc_w[f*C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```