```hypothesis
Family: label-conv1d — a tiny 1D CNN (8 filters × kernel 5, ReLU, global average pooling, linear head).
Why: anomalies are local temporal patterns (spike, level shift, frequency change) that convolution detects better than per-byte linear models.
Failure signal: dev accuracy ≤ label-linear (≈0.95) or inference cost > 2× label-linear.
```
```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position standardization → Conv1D(8 filters, kernel=5, stride=1, no padding) → ReLU →
GlobalAveragePooling → Linear(2). Trained with Adam (lr=3e-3, L2=1e-4), batch 64, 30 epochs, seed 1.
Weights layout (little-endian):
  magic(0x434F4E31), d, F, K, C
  mean[d], std[d] (float32)
  conv_w[F][K] (float32), conv_b[F] (float32)
  lin_w[F][C] (float32), lin_b[C] (float32)"""
import json, math, struct, sys

import numpy as np

F, K, SEED, LR, L2, BATCH, EPOCHS = 8, 5, 1, 3e-3, 1e-4, 64, 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        ln = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + ln])
        i += 4 + ln
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # per-position standardization
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # init conv weights (F, K)
    scale = math.sqrt(6.0 / K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # init linear weights (F, C)
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = Xn.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    t = 0

    def softmax_grad(logits, labels):
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return (probs / len(labels)).astype(np.float32)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx]          # (b, d)
            yb = y[idx]           # (b,)
            b = xb.shape[0]

            # conv forward: (b, d-K+1, F)
            conv_out = np.zeros((b, d - K + 1, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += xb[:, k:k + d - K + 1] * conv_w[f, k]
            conv_out += conv_b
            relu = np.maximum(conv_out, 0)

            # global average pooling: (b, F)
            pool = relu.mean(axis=1)

            # linear forward
            logits = pool @ lin_w + lin_b

            # loss grad
            g = softmax_grad(logits, yb)          # (b, C)

            # linear grad
            d_lin_w = pool.T @ g + L2 * lin_w     # (F, C)
            d_lin_b = g.sum(axis=0)               # (C,)
            d_pool = g @ lin_w.T                  # (b, F)

            # pool grad (average over time)
            d_relu = d_pool[:, None, :] / (d - K + 1)   # (b, 1, F) -> broadcast
            d_relu = np.broadcast_to(d_relu, (b, d - K + 1, F))
            d_relu[relu == 0] = 0.0

            # conv grad
            d_conv_w = np.zeros_like(conv_w)
            d_conv_b = d_relu.sum(axis=(0, 1))
            for f in range(F):
                for k in range(K):
                    d_conv_w[f, k] = (xb[:, k:k + d - K + 1] * d_relu[:, :, f]).sum() + L2 * conv_w[f, k]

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
    out = struct.pack("<5i", 0x434F4E31, d, F, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || d != 64 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L*(d + d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + F*K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // standardize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d + ReLU
        int T = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f*K;
            float b = conv_b[f];
            for (int t = 0; t < T; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += xn[t+kk] * w[kk];
                conv_out[t*F + f] = sum > 0 ? sum : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < T; t++) sum += conv_out[t*F + f];
            pool[f] = sum / T;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[f*C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```