```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 5, ReLU, global average pooling, linear) on per-position z-scored bytes. It captures local temporal patterns (spikes, frequency shifts) that a linear model misses, while staying extremely fast (≈2k FLOPs/item). If dev accuracy does not beat label-linear, the anomalies are not locally detectable or the model capacity is too low.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: input (64) -> per-position z-score -> Conv1d(8 filters, kernel=5, pad=2) -> ReLU -> GlobalAvgPool -> Linear(2) -> softmax.
Exported weights: magic, d, F, K, C; mean[d], std[d]; conv_w[F*K], conv_b[F]; fc_w[F*C], fc_b[C] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 100
FILTERS = 8
KERNEL = 5
PAD = KERNEL // 2  # 2 for kernel=5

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
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position z-score
    rng = np.random.default_rng(SEED)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((X - mean) / std).astype(np.float32)  # (n, d)

    # parameters
    # conv: (F, 1, K) -> we store as (F, K)
    conv_w = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    fc_w = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Adam constants
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Z[idx]          # (b, d)
            yy = y[idx]         # (b,)
            b = x.shape[0]

            # --- forward ---
            # pad input: (b, d+2*PAD)
            x_pad = np.pad(x, ((0,0), (PAD, PAD)), mode='constant')
            # im2col: (b, d, K)
            x_col = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL, axis=1)  # (b, d, K)
            # conv: (b, d, F)
            conv_out = x_col @ conv_w.T + conv_b  # (b, d, F)
            relu_out = np.maximum(conv_out, 0)
            # global avg pool: (b, F)
            pool_out = relu_out.mean(axis=1)
            # fc: (b, C)
            logits = pool_out @ fc_w + fc_b
            # softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # loss gradient
            grad_logits = probs.copy()
            grad_logits[np.arange(b), yy] -= 1.0
            grad_logits /= b

            # --- backward ---
            # fc
            grad_fc_w = pool_out.T @ grad_logits          # (F, C)
            grad_fc_b = grad_logits.sum(axis=0)           # (C,)
            grad_pool = grad_logits @ fc_w.T              # (b, F)

            # global avg pool
            grad_relu = grad_pool[:, None, :] / d         # (b, 1, F) -> broadcast to (b, d, F)

            # ReLU
            grad_conv = grad_relu * (conv_out > 0)        # (b, d, F)

            # conv
            # grad_conv_w = sum_{b,t} grad_conv[b,t,f] * x_col[b,t,k]
            grad_conv_w = grad_conv.transpose(0,2,1).reshape(-1, FILTERS).T @ x_col.reshape(-1, KERNEL)  # (F, K)
            grad_conv_b = grad_conv.sum(axis=(0,1))       # (F,)

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # --- export ---
    magic = 0x434F4E56  # "CONV"
    out = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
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
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0/1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20 + (size_t)(d*2 + F*K + F + F*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float x_norm[64];
    float padded[64 + 4];  // 64 + 2*PAD, PAD=2
    float conv_out[64][8];
    float pool[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // pad with zeros (PAD=2 on each side)
        memset(padded, 0, sizeof(padded));
        memcpy(padded + 2, x_norm, d * sizeof(float));

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *kw = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += padded[t + kk] * kw[kk];
                }
                conv_out[t][f] = sum > 0 ? sum : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t][f];
            pool[f] = sum / d;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * fc_w[f * C + c];
            scores[c] = sum;
        }

        // argmax
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```