```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear). Anomalies are localized temporal patterns (spikes, level shifts, frequency changes) that a small convolutional layer can detect better than per-position linear models. With 8 filters of kernel size 3, the model adds ~2x the compute of label-linear but should capture local motifs. If dev accuracy does not exceed label-linear by ≥1%, the extra complexity is not justified.
```
```python
"""label-conv1d: 1D convolution (8 filters, kernel 3) + global max pooling + linear.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x434E4E31, d=64, K=3, F=8, C=2;
float32 mean[d], std[d], conv_w[F*K], conv_b[F], fc_w[F*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
F = 8          # number of filters
K = 3          # kernel size
C = 2          # classes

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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position z-score statistics
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    X_norm = ((X - mean) / std).astype(np.float32)  # (n, d)

    # initialize conv weights (He init for ReLU)
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # initialize fc weights (Xavier)
    fc_w = rng.uniform(-1, 1, size=(F, C)).astype(np.float32) * math.sqrt(6.0 / F)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward_batch(xb):
        # xb: (B, d)
        B = xb.shape[0]
        # conv: (B, d-K+1, F)
        conv_out = np.zeros((B, d - K + 1, F), dtype=np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += xb[:, k:k + d - K + 1] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pooling over time
        pooled = conv_out.max(axis=1)  # (B, F)
        # fc
        logits = pooled @ fc_w + fc_b  # (B, C)
        return logits, pooled

    def softmax_cross_entropy_grad(logits, yb):
        # logits (B, C), yb (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # gradient w.r.t logits

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_norm[idx], y[idx]
            logits, pooled = forward_batch(xb)
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # gradients
            g_fc_w = pooled.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            g_pooled = g_logits @ fc_w.T  # (B, F)

            # backprop through max pooling: need indices of max
            # recompute conv_out to get max positions (could store during forward)
            # For simplicity, recompute conv_out for this batch
            B = xb.shape[0]
            conv_out = np.zeros((B, d - K + 1, F), dtype=np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += xb[:, k:k + d - K + 1] * conv_w[f, k]
                conv_out[:, :, f] += conv_b[f]
            # ReLU mask
            relu_mask = (conv_out > 0).astype(np.float32)
            # max pooling indices
            max_idx = conv_out.argmax(axis=1)  # (B, F)
            g_conv_out = np.zeros_like(conv_out)
            for b in range(B):
                for f in range(F):
                    g_conv_out[b, max_idx[b, f], f] = g_pooled[b, f]
            g_conv_out *= relu_mask

            # gradients for conv weights
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    # g_conv_w[f,k] = sum_b sum_t xb[b, t+k] * g_conv_out[b, t, f]
                    # vectorized:
                    g_conv_w[f, k] = np.sum(xb[:, k:k + d - K + 1] * g_conv_out[:, :, f])
                g_conv_b[f] = np.sum(g_conv_out[:, :, f])
            g_conv_w += L2 * conv_w

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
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
    header = struct.pack("<5i", magic, d, K, F, C)
    body = (
        mean.tobytes() +
        std.tobytes() +
        conv_w.tobytes() +
        conv_b.tobytes() +
        fc_w.tobytes() +
        fc_b.tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (d + d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xnorm[64];
    float conv_out[62][8];  // d-K+1 = 62, F=8
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }
        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d - K + 1; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += xnorm[t + kk] * conv_w[f * K + kk];
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[0][f];
            for (int t = 1; t < d - K + 1; t++) {
                if (conv_out[t][f] > mx) mx = conv_out[t][f];
            }
            pooled[f] = mx;
        }
        // fc
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```