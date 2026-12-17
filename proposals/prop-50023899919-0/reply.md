```hypothesis
Family: label-fft-linear. Anomalies (spike, level shift, frequency change) have distinct spectral signatures. A linear classifier on 33 FFT magnitudes (from 64-sample windows) captures these global patterns better than per-byte linear model. Expected: higher dev accuracy than label-linear with similar inference cost (33 features vs 64*256 table). Failure: if dev accuracy <= label-linear.
```

```python
"""label-fft-linear: linear classifier on FFT magnitudes of 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4646544C  # 'LTF' in little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Dequantize: (x+4)/8*255 = byte  => x = byte/255*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # Real FFT -> 33 magnitudes (bins 0..32)
    X_fft = np.fft.rfft(X, axis=1)          # (n, 33) complex64
    Z = np.abs(X_fft).astype(np.float32)    # (n, 33)
    n, k = Z.shape                          # k = 33

    rng = np.random.default_rng(SEED)
    # Logistic regression weights: W (k, C), b (C)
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
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights: magic, d_feat, H, C, then W (k*C floats), b (C floats)
    out = struct.pack("<4i", MAGIC, k, 0, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-fft-linear inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one-byte class (0/1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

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

/* In-place complex FFT of 64 points (real, imag arrays). Output in normal order. */
static void fft64(float *real, float *imag) {
    /* Bit-reversal permutation */
    for (int i = 0; i < 64; i++) {
        int j = 0;
        for (int k = 0; k < 6; k++) j = (j << 1) | ((i >> k) & 1);
        if (j > i) {
            float tr = real[i]; real[i] = real[j]; real[j] = tr;
            float ti = imag[i]; imag[i] = imag[j]; imag[j] = ti;
        }
    }
    /* Iterative FFT */
    for (int len = 2; len <= 64; len <<= 1) {
        float angle = -2.0f * M_PI / len;
        float wlen_re = cosf(angle);
        float wlen_im = sinf(angle);
        for (int i = 0; i < 64; i += len) {
            float w_re = 1.0f, w_im = 0.0f;
            for (int j = 0; j < len/2; j++) {
                int u = i + j;
                int v = i + j + len/2;
                float re_u = real[u], im_u = imag[u];
                float re_v = real[v] * w_re - imag[v] * w_im;
                float im_v = real[v] * w_im + imag[v] * w_re;
                real[u] = re_u + re_v; imag[u] = im_u + im_v;
                real[v] = re_u - re_v; imag[v] = im_u - im_v;
                /* Update w *= wlen */
                float nw_re = w_re * wlen_re - w_im * wlen_im;
                float nw_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re; w_im = nw_im;
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4646544C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int k = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C != 2 || k != 33) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * k * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *b = W + k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float real[64], imag[64], mag[33], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }
        /* Dequantize: x = byte/255*8 - 4 */
        for (int j = 0; j < 64; j++) {
            real[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
            imag[j] = 0.0f;
        }
        fft64(real, imag);
        /* Magnitudes of bins 0..32 */
        for (int j = 0; j < 33; j++) {
            mag[j] = sqrtf(real[j]*real[j] + imag[j]*imag[j]);
        }
        /* Linear classification */
        for (int c = 0; c < 2; c++) {
            float sum = b[c];
            for (int j = 0; j < 33; j++) sum += mag[j] * W[j * 2 + c];
            score[c] = sum;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```