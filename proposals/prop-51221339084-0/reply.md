```hypothesis
Family: label-conv1d (1D convolution + global average pooling + linear).
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a small 1D convolution with few filters captures them translation-invariantly, while global pooling yields a fixed-size representation for the linear head. This should outperform the per-position linear model (label-linear) on accuracy with only ~1k weights.
Failure signal: dev accuracy ≤ label-linear (≈0.95) or inference cost > 2× label-linear.
```

```python
"""label-conv1d: 1D conv (K=5, F=8) + ReLU + global average pooling + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only.
Weights format (little-endian):
  magic=0x434F4E56, d=64, C=2, F=8, K=5
  mean[64], std[64] (float32)
  conv_w[K*F], conv_b[F] (float32)
  fc_w[F*C], fc_b[C] (float32)"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 5          # filters, kernel size
PAD = K // 2         # same padding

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
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # per-position z-score normalization (ordinal)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = (X.astype(np.float32) - mean) / std       # (n, 64)

    # init weights
    conv_w = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / K)).astype(np.float32)  # (K, F)
    conv_b = np.zeros(F, np.float32)
    fc_w   = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)  # (F, C)
    fc_b   = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):          # x: (B, 64)
        # pad
        xp = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')   # (B, 64+2PAD)
        # conv: (B, 64, F)
        out = np.zeros((x.shape[0], d, F), np.float32)
        for i in range(d):
            out[:, i, :] = xp[:, i:i+K] @ conv_w
        out += conv_b
        out = np.maximum(out, 0)                 # ReLU
        # global average pooling -> (B, F)
        gap = out.mean(axis=1)
        # linear
        logits = gap @ fc_w + fc_b
        return logits, out, gap

    def backward(g_logits, out, gap, x):  # g_logits: (B, C)
        B = x.shape[0]
        # fc
        g_fc_w = gap.T @ g_logits + L2 * fc_w
        g_fc_b = g_logits.sum(axis=0)
        g_gap = g_logits @ fc_w.T                        # (B, F)
        # pool
        g_out = g_gap[:, None, :] / d                    # (B, 1, F) -> broadcast
        # ReLU
        g_out *= (out > 0)
        # conv
        g_conv_w = np.zeros_like(conv_w)
        g_conv_b = g_out.sum(axis=(0,1))
        xp = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')
        for i in range(d):
            g_conv_w += xp[:, i:i+K].T @ g_out[:, i, :]
        g_conv_w += L2 * conv_w
        # input gradient not needed
        return [g_conv_w, g_conv_b, g_fc_w, g_fc_b]

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, out, gap = forward(xb)
            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            prob = exp / exp.sum(axis=1, keepdims=True)
            prob[np.arange(len(yb)), yb] -= 1.0
            g_logits = prob / len(yb)
            grads = backward(g_logits, out, gap, xb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434F4E56  # "CONV"
    blob = struct.pack("<5i", magic, d, C, F, K)
    blob += mean.astype("<f4").tobytes()
    blob += std.astype("<f4").tobytes()
    blob += conv_w.astype("<f4").tobytes()   # (K, F) row-major
    blob += conv_b.astype("<f4").tobytes()
    blob += fc_w.astype("<f4").tobytes()     # (F, C) row-major
    blob += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: see train.py. */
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint8_t *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K/2;
    long expected = 20 + (long)d*4*2 + (long)K*F*4 + F*4 + (long)F*C*4 + C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;                    // [K][F]
    const float *conv_b = conv_w + K*F;
    const float *fc_w   = conv_b + F;                 // [F][C]
    const float *fc_b   = fc_w + F*C;

    uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64], conv_out[64][8], gap[8], logits[2];
    uint8_t rec_in[64], rec_out[1];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld len %u != %d\n", i, k, d); return 3; }
        memcpy(rec_in, xi, d);

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (rec_in[j] - mean[j]) / std[j];

        // conv1d same padding
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    acc += val * conv_w[kk*F + f];
                }
                conv_out[t][f] = acc > 0 ? acc : 0;   // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t][f];
            gap[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += gap[f] * fc_w[f*C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        rec_out[0] = best;
        put_rec(stdout, rec_out, 1);
    }
    return 0;
}
```