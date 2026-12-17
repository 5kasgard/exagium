```hypothesis
Family: label-goertzel16. Normal windows are noisy sinusoids → energy concentrates at a single frequency; anomalies (spike, level shift, frequency change) spread or shift spectral energy. 16 fixed-frequency Goertzel powers (DC to Nyquist) capture this structure in 16 features vs 64 raw bytes. A linear classifier on these features exploits the signal geometry, beating per-byte linear at ~2k FLOPs/item. Failure if quantization destroys spectral contrast or anomalies are too brief to affect power.
```

```python
"""label-goertzel16: 16-bin Goertzel power features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x474F4552  # 'GOER'
NFREQ = 16
# 16 equally spaced frequencies from 0 to Nyquist (k=0,2,4,...,30 for N=64)
K_VALS = np.arange(0, 32, 2, dtype=np.int32)
OMEGAS = 2 * np.pi * K_VALS / 64.0
COEFFS = 2.0 * np.cos(OMEGAS).astype(np.float32)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def goertzel_powers(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, NFREQ) float32 power."""
    n = X_bytes.shape[0]
    Xf = X_bytes.astype(np.float32)  # use quantized values directly
    powers = np.zeros((n, NFREQ), dtype=np.float32)
    for fi, coeff in enumerate(COEFFS):
        s1 = np.zeros(n, np.float32)
        s2 = np.zeros(n, np.float32)
        for t in range(64):
            x = Xf[:, t]
            s0 = x + coeff * s1 - s2
            s2 = s1
            s1 = s0
        powers[:, fi] = s1 * s1 + s2 * s2 - coeff * s1 * s2
    return powers


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X.shape[1] == 64

    rng = np.random.default_rng(SEED)
    # Feature extraction
    Z = goertzel_powers(X)  # (n, 16)
    # Z-score per feature
    mean = Z.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = Z.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std == 0] = 1.0
    Z = (Z - mean) / std  # (n, 16) float32

    n, k = Z.shape
    # Linear model: W (k, C), b (C)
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

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, nfeat, nclass, mean[16], std[16], W[16*2], b[2]
    out = struct.pack("<3i", MAGIC, NFREQ, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()   # row-major (feat, class)
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-goertzel16 infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x474F4552 || hdr[1] != 16 || hdr[2] != 2) { fprintf(stderr, "bad weights header\n"); return 3; }
    int nfeat = hdr[1], nclass = hdr[2];
    float *ptr = (float *)(hdr + 3);
    float *mean = ptr; ptr += nfeat;
    float *std = ptr; ptr += nfeat;
    float *W = ptr; ptr += nfeat * nclass;  // row-major [feat][class]
    float *bias = ptr;
    long expected = 12 + 4L * (2 * nfeat + nfeat * nclass + nclass);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    // Hardcoded Goertzel coefficients for k=0,2,4,...,30 (N=64)
    static const float coeffs[16] = {
        2.0000000f,  1.9828897f,  1.9318517f,  1.8477591f,
        1.7320508f,  1.5868241f,  1.4142135f,  1.2170737f,
        1.0000000f,  0.7653669f,  0.5176381f,  0.2610524f,
        0.0000000f, -0.2610524f, -0.5176381f, -0.7653669f
    };

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Compute 16 Goertzel powers
        for (int fi = 0; fi < 16; fi++) {
            float coeff = coeffs[fi];
            float s1 = 0.0f, s2 = 0.0f;
            for (int t = 0; t < 64; t++) {
                float xf = (float)xi[t];
                float s0 = xf + coeff * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            float power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
            feat[fi] = (power - mean[fi]) / std[fi];
        }

        // Linear classification
        score[0] = bias[0]; score[1] = bias[1];
        for (int fi = 0; fi < 16; fi++) {
            float f = feat[fi];
            score[0] += f * W[fi * 2 + 0];
            score[1] += f * W[fi * 2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```