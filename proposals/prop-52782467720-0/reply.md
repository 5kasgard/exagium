```hypothesis
Family: label-cnn1d — a tiny 1D CNN (8 filters, kernel 5, global average pooling, linear head).
Why: Anomalies are local (spike, level shift, frequency change); a small convolutional layer captures these
     translation-invariant patterns better than a linear model, while staying extremely cheap (≈2k MACs/item).
Failure signal: If dev accuracy ≤ 0.9695 (label-linear) or instructions/item > 10k, the family is not worthwhile.
```

```python
"""label-cnn1d: 1D CNN (8 filters, kernel 5) + global avg pool + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  magic(0x434E4E31), d=64, F=8, K=5, C=2,
  conv_w[F][K] (float32), conv_b[F] (float32),
  fc_w[F][C] (float32), fc_b[C] (float32)."""
import json, math, struct, sys

import numpy as np

F, K, SEED = 8, 5, 1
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
    assert d == 64 and C == 2

    # dequantize: byte -> float approx original signal in [-4,4]
    Xf = (X.astype(np.float32) / 255.0) * 8.0 - 4.0  # (N, 64)

    rng = np.random.default_rng(SEED)
    # conv weights: (F, K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # fc weights: (F, C)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xf.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    # im2col indices for fast conv
    col_idx = np.arange(K)[None, :] + np.arange(d - K + 1)[:, None]  # (60, 5)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xf[idx]                 # (B, 64)
            yy = y[idx]                 # (B,)
            B = x.shape[0]

            # forward conv: (B, 60, K) @ (K, F) -> (B, 60, F)
            x_col = x[:, col_idx]       # (B, 60, K)
            conv_out = x_col @ conv_w.T + conv_b  # (B, 60, F)
            h = np.maximum(conv_out, 0)           # ReLU

            # global average pool over time (60)
            pooled = h.mean(axis=1)               # (B, F)

            # fc
            logits = pooled @ fc_w + fc_b         # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)  # (B, C)

            # fc gradients
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w   # (F, C)
            grad_fc_b = grad_logits.sum(axis=0)              # (C,)

            # backprop through pool
            grad_pooled = grad_logits @ fc_w.T               # (B, F)
            grad_h = grad_pooled[:, None, :] / 60.0          # (B, 1, F) broadcast to (B, 60, F)

            # ReLU mask
            grad_h *= (h > 0).astype(np.float32)

            # conv gradients
            # grad_conv_w = sum_b (x_col[b].T @ grad_h[b])  -> (K, F)
            grad_conv_w = np.zeros((K, F), np.float32)
            grad_conv_b = np.zeros(F, np.float32)
            for b in range(B):
                grad_conv_w += x_col[b].T @ grad_h[b]
                grad_conv_b += grad_h[b].sum(axis=0)
            grad_conv_w = grad_conv_w.T + L2 * conv_w  # (F, K)
            grad_conv_b += L2 * conv_b

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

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
    out = struct.pack("<5i", magic, d, F, K, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0 or 1). */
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
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w   = conv_b + F;
    const float *fc_b   = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pooled   = malloc(F * sizeof(float));
    float *logits   = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // dequantize and conv + ReLU
        for (int t = 0; t < d - K + 1; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    float xv = (xi[t + kk] / 255.0f) * 8.0f - 4.0f;
                    sum += xv * conv_w[f * K + kk];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d - K + 1; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / (d - K + 1);
        }

        // fc
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```