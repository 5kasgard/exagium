```hypothesis
The anomaly windows are quantized noisy sinusoids; anomalies (spike, level shift, frequency change) alter the spectral content. A logistic regression on the first 8 DFT coefficients (16 real features) captures frequency information far more efficiently than raw bytes. This should beat label-linear on dev accuracy with only 16 features vs 64, reducing inference cost (fewer multiply-adds). If dev accuracy does not exceed label-linear by at least 0.5%, the spectral assumption is invalid for this quantization/noise level.
```

```python
"""Spectral logistic regression for anomaly detection: train.py
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100
K = 8                     # number of DFT frequencies (0..K-1)
MAGIC = 0x414E4F4D        # 'ANOM' little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dft_features(X_bytes):
    # X_bytes: (n, 64) uint8 -> float in [-4, 4]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0
    n = X.shape[0]
    t = np.arange(64, dtype=np.float32)
    freqs = np.arange(K, dtype=np.float32)[:, None]   # (K,1)
    cos_table = np.cos(2 * np.pi * freqs * t / 64)    # (K,64)
    sin_table = np.sin(2 * np.pi * freqs * t / 64)    # (K,64)
    real = X @ cos_table.T                            # (n,K)
    imag = -X @ sin_table.T                           # (n,K)
    return np.concatenate([real, imag], axis=1)       # (n, 2K)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    Z = dft_features(X_bytes).astype(np.float32)      # (n, 16)
    n, d = Z.shape
    rng = np.random.default_rng(SEED)

    # Linear model: W (d x C), b (C)
    W = (rng.uniform(-1, 1, (d, C)) * np.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, int(np.ceil(SAMPLES / n)))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            g = softmax_grad(scores, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin: magic, d, C, W (d*C float32), b (C float32)
    out = struct.pack("<iii", MAGIC, d, C)
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Spectral logistic regression inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (quantized sinusoid). Output: one byte class (0/1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define K 8
#define D (2*K)
#define MAGIC 0x414E4F4D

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

/* Precomputed cos/sin tables for DFT frequencies 0..K-1, time 0..63 */
static const float cos_table[K][64] = {
#include "cos_table.inc"
};
static const float sin_table[K][64] = {
#include "sin_table.inc"
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != D || C != 2 || nw != 12 + 4L*d*C + 4L*C) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 3);
    const float *b = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float features[D];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Convert bytes to float [-4,4] and compute DFT features */
        for (int f = 0; f < K; f++) {
            float re = 0.0f, im = 0.0f;
            for (int t = 0; t < 64; t++) {
                float val = (xi[t] / 255.0f) * 8.0f - 4.0f;
                re += val * cos_table[f][t];
                im -= val * sin_table[f][t];
            }
            features[f] = re;
            features[K + f] = im;
        }

        /* Linear classification */
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < d; j++) {
            scores[0] += features[j] * W[j*2 + 0];
            scores[1] += features[j] * W[j*2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```