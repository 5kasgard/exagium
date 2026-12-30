```hypothesis
A tiny 1D CNN with 8 filters of kernel size 3, ReLU, global max pooling, and a linear classifier.
It captures local temporal patterns (spikes, level shifts, frequency changes) better than per-position linear models.
With only ~200 parameters, inference is fast (a few hundred ops/item). If dev accuracy does not exceed 0.97, the family fails.
```

```python
"""Tiny 1D CNN for anomaly detection: 8 filters, kernel 3, ReLU, global max pool, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, Adam lr=3e-3, L2=1e-4, batch 64, max epochs 100.
Weights format: magic 0x434E4E31, d, K, H, C; float32 mean[d], std[d], conv_w[H][K], conv_b[H], fc_w[H][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K = 3          # kernel size
H = 8          # number of filters
MAGIC = 0x434E4E31  # 'CNN1'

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
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position normalization
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    Z = ((X - mean) / std).astype(np.float32)  # (n, d)

    rng = np.random.default_rng(SEED)
    # He initialization for conv (fan_in = K)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (H, K))).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    # He initialization for fc (fan_in = H)
    fc_w = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    d_out = d - K + 1

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = z.shape[0]

            # forward conv
            conv_out = np.zeros((B, H, d_out), np.float32)
            for h in range(H):
                for i in range(d_out):
                    conv_out[:, h, i] = conv_b[h] + np.dot(z[:, i:i+K], conv_w[h])
            relu_out = np.maximum(conv_out, 0)
            # global max pool + argmax
            pooled = np.max(relu_out, axis=2)          # (B, H)
            argmax = np.argmax(relu_out, axis=2)       # (B, H)

            # fc
            logits = pooled @ fc_w + fc_b              # (B, C)
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)   # (B, C)

            # backward fc
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w   # (H, C)
            grad_fc_b = grad_logits.sum(axis=0)              # (C)
            grad_pooled = grad_logits @ fc_w.T               # (B, H)

            # backward max pool
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for h in range(H):
                    grad_relu[b, h, argmax[b, h]] = grad_pooled[b, h]

            # backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # backward conv
            grad_conv_b = grad_conv.sum(axis=(0, 2))         # (H,)
            grad_conv_w = np.zeros_like(conv_w)
            for h in range(H):
                for k in range(K):
                    grad_conv_w[h, k] = np.sum(grad_conv[:, h, :] * z[:, k:k+d_out])
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    out = struct.pack("<5i", MAGIC, d, K, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Tiny 1D CNN inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte class (0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || K != 3 || H != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20
        + 4L*(2*d + H*K + H + H*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + H*K;
    const float *fc_w   = conv_b + H;
    const float *fc_b   = fc_w + H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *conv_out = malloc(H * (d - K + 1) * sizeof(float));
    float *pooled = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            float v = (xi[j] - mean[j]) / std[j];
            in_f[j] = v;
        }
        // conv + ReLU
        int d_out = d - K + 1;
        for (int h = 0; h < H; h++) {
            const float *w = conv_w + h*K;
            float b = conv_b[h];
            float max_val = -1e30f;
            for (int p = 0; p < d_out; p++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) acc += in_f[p+kk] * w[kk];
                float relu = acc > 0 ? acc : 0;
                if (relu > max_val) max_val = relu;
            }
            pooled[h] = max_val;
        }
        // fc
        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = fc_b[c];
            for (int h = 0; h < H; h++) score += pooled[h] * fc_w[h*C + c];
            if (score > best_score) { best_score = score; best_class = (unsigned char)c; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```