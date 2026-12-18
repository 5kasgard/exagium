```hypothesis
Family: label-dft. The anomaly task consists of 64-sample quantized noisy sinusoids where anomalies are spikes, level shifts, or frequency changes. A logistic regression on DFT magnitudes (33 bins) captures frequency-domain signatures of these anomalies far better than a linear model on raw time-domain bytes. The model is tiny (33*2 weights + bias) and inference requires only a 64-point DFT (33 bins) plus a dot product, which is very fast. If dev accuracy does not exceed label-linear by at least 1%, the DFT features are insufficient for this anomaly type.
```

```python
"""label-dft: logistic regression on DFT magnitudes of 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: uint32 magic 0x4446544C, F=33, C=2, float32 W[F*C], float32 b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 33  # number of DFT bins (rfft of 64 real samples gives 33)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def dft_magnitudes(X_float):
    # X_float: (n, 64)
    # Use numpy rfft for speed and exact match with inference formula
    return np.abs(np.fft.rfft(X_float, n=64)).astype(np.float32)  # (n, 33)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2
    C = card["classes"]

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    X_float = dequantize(X_bytes)
    Z = dft_magnitudes(X_float)  # (n, F)
    n, F_act = Z.shape
    assert F_act == F

    rng = np.random.default_rng(SEED)
    # Logistic regression weights
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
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
            # softmax gradient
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

    # Write weights.bin
    magic = 0x4446544C  # 'LDFT'
    out = struct.pack("<3I", magic, F, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-dft infer.c: ./infer weights.bin in.rec N
 * Input: 64-byte records (quantized). Output: one byte class (0/1).
 * Weights format: uint32 magic=0x4446544C, F=33, C=2, float W[F*C], float b[C].
 * Inference: dequantize -> 64-point DFT (33 bins) -> magnitude -> linear -> argmax. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x4446544C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t F = hd[1], C = hd[2];
    if (F != 33 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 12 + 4 * (F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 3);
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Precompute DFT basis for 64-point rfft (33 bins). */
    float cos_tbl[33][64], sin_tbl[33][64];
    for (int k = 0; k < 33; k++) {
        for (int n = 0; n < 64; n++) {
            double ang = 2.0 * M_PI * k * n / 64.0;
            cos_tbl[k][n] = cos(ang);
            sin_tbl[k][n] = sin(ang);
        }
    }

    float features[33];
    float scores[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Dequantize: x_float = (byte/255)*8 - 4 */
        float xf[64];
        for (int n = 0; n < 64; n++) xf[n] = (xi[n] / 255.0f) * 8.0f - 4.0f;

        /* Compute DFT magnitudes for 33 bins */
        for (int bin = 0; bin < 33; bin++) {
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < 64; n++) {
                re += xf[n] * cos_tbl[bin][n];
                im += xf[n] * sin_tbl[bin][n];
            }
            features[bin] = sqrtf(re * re + im * im);
        }

        /* Linear classification */
        for (int c = 0; c < 2; c++) {
            float sum = b[c];
            for (int f = 0; f < 33; f++) sum += features[f] * W[f * 2 + c];
            scores[c] = sum;
        }

        out_byte = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```