```hypothesis
We propose a 1D convolutional family "label-conv1d" with a single convolutional layer (16 filters, kernel size 5) followed by global max pooling and a linear classifier. This captures local temporal patterns (spikes, level shifts, frequency changes) better than the per-position linear model. If dev accuracy does not exceed label-linear by at least 1%, the family is not justified.
```
```python
"""1D convolutional family for anomaly detection: 64-byte windows -> 16 filters (kernel 5) -> global max pool -> 2-class linear.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exported weights: magic 0x434F4E31, d=64, F=16, K=5, C=2; float32 mean[d], std[d], conv_w[F*K], conv_b[F], fc_w[F*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

F = 16          # number of filters
K = 5           # kernel size
SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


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
    assert d == 64 and C == 2 and F == 16 and K == 5

    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (n, d)

    # model parameters
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w   = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b   = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    Xn32 = Xn.astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn32[idx]          # (b, d)
            yy = y[idx]            # (b,)
            b = x.shape[0]

            # forward
            # conv: (b, F, d-K+1)
            conv_out = np.zeros((b, F, d - K + 1), np.float32)
            for f in range(F):
                for p in range(d - K + 1):
                    conv_out[:, f, p] = np.dot(x[:, p:p+K], conv_w[f]) + conv_b[f]
            relu = np.maximum(conv_out, 0)
            pool = relu.max(axis=2)                     # (b, F)
            scores = pool @ fc_w + fc_b                 # (b, C)

            # softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            probs /= b                                   # (b, C)

            # gradients
            grad_fc_w = pool.T @ probs + L2 * fc_w       # (F, C)
            grad_fc_b = probs.sum(axis=0)                # (C,)

            # backprop to pool
            grad_pool = probs @ fc_w.T                   # (b, F)

            # backprop through max pool: route gradient to max position
            grad_relu = np.zeros_like(relu)
            for i in range(b):
                for f in range(F):
                    max_pos = np.argmax(relu[i, f])
                    grad_relu[i, f, max_pos] = grad_pool[i, f]

            # backprop through ReLU (already zero where relu==0)
            grad_conv = grad_relu

            # gradients for conv_w and conv_b
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for p in range(d - K + 1):
                    grad_conv_w[f] += np.dot(grad_conv[:, f, p], x[:, p:p+K])
                grad_conv_b[f] = grad_conv[:, f].sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t = 0
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                t += 1
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434F4E31  # 'CON1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean.astype(np.float32).tobytes()
    out += std.astype(np.float32).tobytes()
    out += conv_w.astype(np.float32).tobytes()
    out += conv_b.astype(np.float32).tobytes()
    out += fc_w.astype(np.float32).tobytes()
    out += fc_b.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* 1D convolutional inference for label-conv1d: ./infer weights.bin in.rec N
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (d + d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *fc_w   = conv_b + F;
    const float *fc_b   = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float conv_out[16][60];   // F x (d-K+1)
    float pool[16];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d + ReLU
        for (int f = 0; f < F; f++) {
            for (int p = 0; p <= d - K; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += xn[p + kk] * conv_w[f * K + kk];
                }
                conv_out[f][p] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f][0];
            for (int p = 1; p <= d - K; p++) if (conv_out[f][p] > m) m = conv_out[f][p];
            pool[f] = m;
        }

        // linear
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