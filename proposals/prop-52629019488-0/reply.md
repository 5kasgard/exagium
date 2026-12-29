```hypothesis
Family: label-fft-linear. Extract 33 FFT magnitude features from each 64-sample window, normalize per feature, then train a logistic regression (linear) classifier. Anomalies (spike, level shift, frequency change) alter the spectral signature, so FFT magnitudes should separate classes better than per-sample z-scored bytes. If dev accuracy does not exceed label-linear, the spectral features may not capture the anomalies sufficiently or the linear classifier is too simple.
```

```python
"""FFT magnitude features + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4646544C  # "LTFF"
F = 33              # 33 unique FFT magnitudes for 64 real samples
C = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    # card["input"]["bytes"] == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Convert bytes to zero-mean float [-1,1]
    X_float = (X_bytes.astype(np.float32) - 127.5) / 127.5

    # FFT magnitudes (real FFT, 64 points -> 33 unique bins)
    X_fft = np.abs(np.fft.rfft(X_float, n=64, axis=1)).astype(np.float32)  # (n, 33)

    # Per-feature normalization
    mean = X_fft.mean(axis=0)
    std = X_fft.std(axis=0) + 1e-8
    Z = (X_fft - mean) / std  # (n, 33)

    rng = np.random.default_rng(SEED)
    # Linear classifier weights: W[33,2], b[2]
    k = F
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, F, C, mean[33], std[33], W[33,2], b[2]
    out = struct.pack("<3i", MAGIC, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* FFT magnitude features + linear classifier for anomaly detection.
 * ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MAGIC 0x4646544C
#define F 33
#define C 2
#define D 64

static float cos_table[F][D];
static float sin_table[F][D];

static void init_tables(void) {
    for (int k = 0; k < F; k++) {
        for (int n = 0; n < D; n++) {
            double angle = 2.0 * M_PI * k * n / D;
            cos_table[k][n] = cos(angle);
            sin_table[k][n] = -sin(angle);   // forward DFT
        }
    }
}

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END); *len = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *rec, uint32_t k) {
    unsigned char hdr[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(hdr, 1, 4, f);
    fwrite(rec, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw != 12 + (F + F + F*C + C) * 4 || hd[0] != MAGIC || hd[1] != F || hd[2] != C) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    float *data = (float *)(hd + 3);
    float *mean = data;
    float *std  = mean + F;
    float *W    = std + F;
    float *b    = W + F*C;

    init_tables();

    long N = atol(argv[3]);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;

    float xf[D];
    float mag[F];
    float feat[F];
    float score[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        for (int n = 0; n < D; n++) xf[n] = (xi[n] - 127.5f) / 127.5f;

        for (int kk = 0; kk < F; kk++) {
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < D; n++) {
                re += xf[n] * cos_table[kk][n];
                im += xf[n] * sin_table[kk][n];
            }
            mag[kk] = sqrtf(re*re + im*im);
        }

        for (int kk = 0; kk < F; kk++) feat[kk] = (mag[kk] - mean[kk]) / std[kk];

        score[0] = b[0]; score[1] = b[1];
        for (int kk = 0; kk < F; kk++) {
            score[0] += feat[kk] * W[kk*C + 0];
            score[1] += feat[kk] * W[kk*C + 1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```