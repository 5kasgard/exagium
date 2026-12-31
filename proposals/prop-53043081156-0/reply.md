```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 5, global average pooling, linear output) with per-position z-scoring. The anomalies are local temporal patterns (spike, level shift, frequency change) that convolutions capture better than a linear model. The model has ~2k parameters, so inference stays fast. If dev accuracy does not beat label-linear by ≥0.5%, the hypothesis fails.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score -> Conv1D (F=8, K=5, ReLU) -> global avg pool -> linear (2 classes).
Weights format (little-endian):
  magic (int32) = 0x434E4E31
  d, F, K, C (int32 each)
  mean[d] (float32), std[d] (float32)
  conv_W[F*K] (float32), conv_b[F] (float32)
  out_W[F*C] (float32), out_b[C] (float32)"""
import json, math, struct, sys

import numpy as np

F, K = 8, 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    assert d == 64 and C == 2 and K <= d
    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float64) - mu) / sd  # (n, d)

    # parameters
    L = d - K + 1
    conv_W = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    out_W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    out_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, out_W, out_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    Xn32 = Xn.astype(np.float32)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn32[idx]          # (b, d)
            yy = y[idx]            # (b,)
            b = x.shape[0]

            # forward
            conv_out = np.zeros((b, F, L), np.float32)
            for f in range(F):
                for tpos in range(L):
                    conv_out[:, f, tpos] = conv_b[f] + np.sum(x[:, tpos:tpos+K] * conv_W[f], axis=1)
            relu_out = np.maximum(conv_out, 0)
            avg_pool = relu_out.mean(axis=2)                 # (b, F)
            scores = avg_pool @ out_W + out_b                # (b, C)
            # softmax cross-entropy
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            d_scores = probs / b                             # (b, C)

            # backward
            d_out_W = avg_pool.T @ d_scores + L2 * out_W
            d_out_b = d_scores.sum(axis=0)
            d_avg_pool = d_scores @ out_W.T                  # (b, F)
            d_relu_out = d_avg_pool[:, :, np.newaxis] / L    # (b, F, L)
            d_conv_out = d_relu_out * (conv_out > 0)

            d_conv_W = np.zeros_like(conv_W)
            d_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    d_conv_W[f, k] = np.sum(d_conv_out[:, f, :] * x[:, k:k+L]) + L2 * conv_W[f, k]
                d_conv_b[f] = np.sum(d_conv_out[:, f, :])

            grads = [d_conv_W, d_conv_b, d_out_W, d_out_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x434E4E31
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += out_W.astype("<f4").tobytes()
    out += out_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, F, K, C
 *   float32 mean[d], std[d]
 *   float32 conv_W[F*K], conv_b[F], out_W[F*C], out_b[C] */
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
    if (C != 2 || d != 64 || K > d || F <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int L = d - K + 1;
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)F * K;
    const float *out_W  = conv_b + F;
    const float *out_b  = out_W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * L);
    float *avg_pool = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // z-score
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];
        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + (long)f * K;
            float b = conv_b[f];
            for (int t = 0; t < L; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += xn[t + kk] * w[kk];
                conv_out[(long)f * L + t] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < L; t++) sum += conv_out[(long)f * L + t];
            avg_pool[f] = sum / L;
        }
        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = out_b[c];
            for (int f = 0; f < F; f++) sum += avg_pool[f] * out_W[(long)f * C + c];
            scores[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```