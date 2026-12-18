```hypothesis
Family: label-haar16 (Haar wavelet transform + 16-unit ReLU MLP).
Why: The data are 64-sample quantized noisy sinusoids; anomalies are localized (spikes, level shifts, frequency changes). Haar wavelets provide multi-resolution analysis: spikes appear as large fine-scale detail coefficients, level shifts affect coarse scales, frequency changes alter the coefficient pattern across scales. A linear model on raw bytes (label-linear) ignores this structure. The MLP on z-scored Haar coefficients learns non-linear combinations of these multi-scale features. Inference computes the fast in-place Haar transform (O(64) adds/subtracts) then a tiny MLP.
Failure signal: Dev accuracy ≤ label-linear, or inference cost (instructions/item) exceeds label-linear by >2×.
```

```python
"""Haar wavelet + MLP family for anomaly detection on quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Computes Haar wavelet transform of 64-byte windows, z-scores coefficients,
trains 64->16->2 MLP with ReLU, exports per-coeff mean/std + weights."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def haar_transform(x):
    """In-place unnormalized Haar transform on last dimension (length 64)."""
    n = x.shape[1]
    assert n == 64
    x = x.copy()
    length = 1
    while length < n:
        for i in range(0, n, 2 * length):
            for j in range(length):
                a = x[:, i + j].copy()
                b = x[:, i + j + length]
                x[:, i + j] = a + b
                x[:, i + j + length] = a - b
        length *= 2
    return x


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X_bytes.shape[1] == 64
    
    # Convert to float and compute Haar transform
    X = X_bytes.astype(np.float32)
    Z = haar_transform(X)
    
    # Z-score each coefficient
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    
    n, k = Z.shape
    assert k == 64
    
    rng = np.random.default_rng(SEED)
    # MLP: 64 -> H -> C
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    
    # Export weights
    # Magic: 0x48414152 ('HAAR')
    out = struct.pack("<4i", 0x48414152, 64, H, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Haar wavelet + MLP for anomaly detection: ./infer weights.bin in.rec N
 * Input: 64 bytes per record. Output: 1 byte class (0 or 1).
 * Weights format: magic(HAAR), d=64, H=16, C=2, mean[64], std[64], W1[64][16], b1[16], W2[16][2], b2[2] */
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

static void haar_transform(float *x) {
    int length = 1;
    while (length < 64) {
        for (int i = 0; i < 64; i += 2 * length) {
            for (int j = 0; j < length; j++) {
                float a = x[i + j];
                float b = x[i + j + length];
                x[i + j] = a + b;
                x[i + j + length] = a - b;
            }
        }
        length *= 2;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x48414152) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 16 || C != 2) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4L * (64 * 2 + 64 * 16 + 16 + 16 * 2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    
    const float *mean = (const float *)(hd + 4);
    const float *std = mean + 64;
    const float *W1 = std + 64;
    const float *b1 = W1 + 64 * 16;
    const float *W2 = b1 + 16;
    const float *b2 = W2 + 16 * 2;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *coeffs = malloc(64 * sizeof(float));
    float *hidden = malloc(16 * sizeof(float));
    float *scores = malloc(2 * sizeof(float));
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        
        for (int j = 0; j < 64; j++) coeffs[j] = (float)xi[j];
        haar_transform(coeffs);
        
        for (int j = 0; j < 64; j++) coeffs[j] = (coeffs[j] - mean[j]) / std[j];
        
        for (int h = 0; h < 16; h++) {
            float sum = b1[h];
            for (int j = 0; j < 64; j++) sum += coeffs[j] * W1[j * 16 + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        
        for (int c = 0; c < 2; c++) {
            float sum = b2[c];
            for (int h = 0; h < 16; h++) sum += hidden[h] * W2[h * 2 + c];
            scores[c] = sum;
        }
        
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    
    return 0;
}
```