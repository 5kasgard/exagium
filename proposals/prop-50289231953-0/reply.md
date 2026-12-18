```hypothesis
Family: label-dft-linear. The input windows are noisy sinusoids; anomalies (spike, level shift, frequency change) manifest as distinct spectral signatures. A 64-point real DFT yields 33 magnitude features that capture frequency, energy, and DC shifts. Logistic regression on these features is lightweight (33×2 weights) and should outperform per-byte linear models by exploiting the signal's harmonic structure. If dev accuracy does not exceed label-linear, the spectral features may be insufficiently discriminative for the specific anomaly types.
```

```python
import json, math, struct, sys
import numpy as np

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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    # Center bytes around 0 (quantization zero is at 128)
    X = X_bytes.astype(np.float32) - 128.0

    # 64-point real DFT -> 33 magnitude features
    X_fft = np.fft.rfft(X.astype(np.float64), n=64)
    X_mag = np.abs(X_fft).astype(np.float32)  # (N, 33)

    # Normalize features
    mean = X_mag.mean(axis=0)
    std = X_mag.std(axis=0)
    std[std == 0] = 1.0
    Z = (X_mag - mean) / std  # (N, 33)

    n, k = Z.shape
    rng = np.random.default_rng(SEED)

    # Logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            # Gradients with L2
            grad_W = z.T @ g + L2 * W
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

    # Export weights.bin: magic, k, C, mean[33], std[33], weight[33*2], bias[2] (all little-endian)
    magic = 0x4446544C  # "DFTL"
    out = struct.pack("<3i", magic, k, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-dft-linear: logistic regression on 33 DFT magnitude features.
 * ./infer weights.bin in.rec N */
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
    if (hd[0] != 0x4446544C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int k = (int)hd[1];
    int C = (int)hd[2];
    if (k != 33 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 12L + 4L*k + 4L*k + 4L*k*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(wb + 12);
    const float *std = mean + k;
    const float *weight = std + k;
    const float *bias = weight + k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Precompute DFT tables for 64-point real DFT (33 bins) */
    float cos_table[33][64];
    float sin_table[33][64];
    for (int bin = 0; bin < 33; bin++) {
        for (int n = 0; n < 64; n++) {
            double angle = 2.0 * M_PI * bin * n / 64.0;
            cos_table[bin][n] = cos(angle);
            sin_table[bin][n] = -sin(angle);   /* DFT uses -j*sin */
        }
    }

    float *mag = malloc(sizeof(float) * k);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *rec = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }

        float input[64];
        for (int n = 0; n < 64; n++) input[n] = (float)rec[n] - 128.0f;

        for (int bin = 0; bin < 33; bin++) {
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < 64; n++) {
                re += input[n] * cos_table[bin][n];
                im += input[n] * sin_table[bin][n];
            }
            mag[bin] = sqrtf(re*re + im*im);
        }

        for (int bin = 0; bin < k; bin++) {
            if (std[bin] != 0.0f) mag[bin] = (mag[bin] - mean[bin]) / std[bin];
            else mag[bin] = 0.0f;
        }

        for (int c = 0; c < C; c++) score[c] = bias[c];
        for (int bin = 0; bin < k; bin++) {
            for (int c = 0; c < C; c++) {
                score[c] += mag[bin] * weight[bin * C + c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(mag);
    free(score);
    if (x) free(x);
    free(wb);
    return 0;
}
```