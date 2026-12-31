```hypothesis
The anomalies (spike, level shift, frequency change) manifest strongly in the frequency domain. A linear model on the 33-bin FFT magnitude spectrum captures these changes effectively while being computationally cheaper than convolutional models. If dev accuracy does not exceed 0.97, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4646544C  # "LTTF"
N_FEATURES = 33     # 64-point real FFT -> 33 bins (0..32)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 rounded and clipped to 0..255 -> x = (byte/255)*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Dequantize and compute FFT magnitudes
    X_float = dequantize(X_bytes)
    fft = np.fft.rfft(X_float, n=64)          # (n, 33) complex
    X_feat = np.abs(fft).astype(np.float32)   # (n, 33)

    # Standardize features
    mean = X_feat.mean(axis=0)
    std = X_feat.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_feat - mean) / std

    n, d = X_norm.shape
    assert d == N_FEATURES

    # Linear model (logistic regression) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_norm[idx], y[idx]
            logits = xb @ W + b
            g = softmax_grad(logits, yb)
            grad_W = xb.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights file
    out = struct.pack("<3i", MAGIC, N_FEATURES, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x4646544C) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 33 || C != 2) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 12 + (long)n_feat * 4 * 2 + (long)n_feat * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std  = mean + n_feat;
    const float *W    = std + n_feat;
    const float *b    = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Precompute cos/sin tables for 33 bins x 64 samples */
    float cos_tbl[33][64], sin_tbl[33][64];
    for (int k = 0; k < 33; k++) {
        for (int n = 0; n < 64; n++) {
            double angle = 2.0 * M_PI * k * n / 64.0;
            cos_tbl[k][n] = cos(angle);
            sin_tbl[k][n] = -sin(angle);  // negative for forward transform
        }
    }

    float feat[33], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Dequantize: x = (byte/255)*8 - 4 */
        float sig[64];
        for (int j = 0; j < 64; j++) sig[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        /* DFT magnitudes for 33 bins */
        for (int kbin = 0; kbin < 33; kbin++) {
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < 64; n++) {
                re += sig[n] * cos_tbl[kbin][n];
                im += sig[n] * sin_tbl[kbin][n];
            }
            feat[kbin] = sqrtf(re*re + im*im);
        }

        /* Standardize and linear model */
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < n_feat; f++) {
            float z = (feat[f] - mean[f]) / std[f];
            for (int c = 0; c < C; c++) scores[c] += z * W[(long)f * C + c];
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```