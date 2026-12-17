```hypothesis
Family: label-haar. Anomalies (spikes, level shifts, frequency changes) manifest at distinct temporal scales; a Haar wavelet transform decomposes the 64-sample window into multi-scale coefficients (64 → 64) where spikes localize to high-frequency details, level shifts to low-frequency approximations, and frequency changes to mid-frequencies. A tiny MLP (H=16) on these decorrelated, standardized coefficients should separate classes better than a linear model on raw bytes. If dev accuracy does not exceed label-linear by ≥1.0 pp, the hypothesis fails.
```
```python
"""label-haar: Haar wavelet features + tiny MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Exports: magic 0x48414152, d=64, H=16, C=2; float32 mean[64], std[64], W1[64][16], b1[16], W2[16][2], b2[2]."""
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
    """In-place Haar wavelet transform on 1D array of length 64 (power of 2)."""
    n = len(x)
    stage = n
    while stage > 1:
        half = stage // 2
        for i in range(half):
            a = x[2 * i]
            b = x[2 * i + 1]
            x[i] = (a + b) * 0.5
            x[i + half] = (a - b) * 0.5
        stage = half
    return x


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_raw.shape
    assert d == 64

    # Compute Haar coefficients for all samples
    X = X_raw.astype(np.float32)
    for i in range(n):
        # Center and scale to [-1, 1] range before transform for stability
        xi = (X[i] - 127.5) / 127.5
        haar_transform(xi)
        X[i] = xi

    # Standardize each coefficient across training set
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    Z = ((X - mean) / std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # Xavier init
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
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
            # Forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # Backward
            g = softmax_grad(logits, yy)                 # [B, C]
            gh = g @ W2.T * (h > 0)                      # [B, H]
            grads = [
                z.T @ gh + L2 * W1,                      # dW1
                gh.sum(0),                               # db1
                h_relu.T @ g + L2 * W2,                  # dW2
                g.sum(0),                                # db2
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    # Magic 0x48414152 ("HAAR"), d, H, C
    out = struct.pack("<4i", 0x48414152, d, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-haar inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: 1 byte class (0 or 1).
 * Weights format: magic 0x48414152, int32 d=64, H=16, C=2;
 * float32 mean[64], std[64], W1[64][16], b1[16], W2[16][2], b2[2]. */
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

/* In-place Haar wavelet transform on float array of length 64. */
static void haar_transform(float *x) {
    int stage = 64;
    while (stage > 1) {
        int half = stage >> 1;
        for (int i = 0; i < half; i++) {
            float a = x[2 * i];
            float b = x[2 * i + 1];
            x[i] = (a + b) * 0.5f;
            x[i + half] = (a - b) * 0.5f;
        }
        stage = half;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x48414152) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (64 + 64 + 64 * 16 + 16 + 16 * 2 + 2);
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
    float *logits = malloc(2 * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float [-1,1] and Haar transform
        for (int j = 0; j < 64; j++) {
            coeffs[j] = (xi[j] - 127.5f) / 127.5f;
        }
        haar_transform(coeffs);

        // Standardize
        for (int j = 0; j < 64; j++) {
            coeffs[j] = (coeffs[j] - mean[j]) / std[j];
        }

        // Hidden layer: ReLU(W1^T * coeffs + b1)
        for (int h = 0; h < 16; h++) {
            float sum = b1[h];
            for (int j = 0; j < 64; j++) {
                sum += coeffs[j] * W1[j * 16 + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < 2; c++) {
            float sum = b2[c];
            for (int h = 0; h < 16; h++) {
                sum += hidden[h] * W2[h * 2 + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```