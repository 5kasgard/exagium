```hypothesis
Family: label-haar (Haar wavelet features + logistic regression).
Why: The input is 64-sample quantized sinusoids; anomalies are spikes (localized high-freq), level shifts (low-freq), or frequency changes (mid-freq). Haar wavelet decorrelates sinusoidal energy into few low-freq coefficients and isolates anomalies into specific detail coefficients across scales. A linear classifier on 64 wavelet coefficients captures these patterns better than per-position linear (label-linear) while adding only ~4k FLOPs/item (63 adds/subs for wavelet + 128 for dot product). Fixed orthonormal transform needs no learned first layer.
Failure signal: Dev accuracy <= label-linear (linear already captures per-position mean-shift from level anomalies) or CPU cost > 2x label-linear.
```

```python
"""label-haar: Haar wavelet features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x48414152 ("HAAR"), int32 d=64, int32 C=2
  float32 mean[d], float32 std[d]
  float32 W[d][C], float32 b[C]"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x48414152  # "HAAR"
INV_SQRT2 = 1.0 / math.sqrt(2.0)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def haar_transform(x):
    """In-place orthonormal Haar wavelet transform on last axis (length power of 2)."""
    n = x.shape[-1]
    assert (n & (n - 1)) == 0
    y = x.copy()
    length = n
    while length > 1:
        half = length // 2
        even = y[..., :length:2]
        odd = y[..., 1:length:2]
        y[..., :half] = (even + odd) * INV_SQRT2
        y[..., half:length] = (even - odd) * INV_SQRT2
        length = half
    return y


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-position z-score normalization (matches label-linear preprocessing)
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X_bytes.astype(np.float32) - mu) / sd).astype(np.float32)

    # Fixed Haar wavelet transform
    X_haar = haar_transform(X_norm)  # (n, 64)

    n, k = X_haar.shape
    assert k == d

    # Logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_haar[idx], y[idx]
            # Softmax gradient
            logits = xb @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad = (probs / len(yb)).astype(np.float32)
            # Gradients with L2
            gW = xb.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # magic, d, C, mean[d], std[d], W[d][C], b[C]
    out = struct.pack("<3i", MAGIC, d, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-haar inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights format (little-endian):
 *   uint32 magic=0x48414152, int32 d=64, int32 C=2
 *   float32 mean[64], float32 std[64], float32 W[64][2], float32 b[2] */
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

/* In-place orthonormal Haar wavelet transform (length 64). */
static void haar_transform(float *x) {
    const float inv_sqrt2 = 0.7071067811865475f;
    float tmp[64];
    int len = 64;
    while (len > 1) {
        int half = len >> 1;
        for (int i = 0; i < len; i += 2) {
            float a = x[i], b = x[i + 1];
            tmp[i >> 1] = (a + b) * inv_sqrt2;
            tmp[half + (i >> 1)] = (a - b) * inv_sqrt2;
        }
        memcpy(x, tmp, len * sizeof(float));
        len = half;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x48414152) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int32_t d = *(int32_t *)(wb + 4);
    int32_t C = *(int32_t *)(wb + 8);
    if (d != 64 || C != 2) { fprintf(stderr, "bad weights: d=%d C=%d\n", d, C); return 3; }
    long expected = 12 + (long)d * 4 * 2 + (long)d * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 12);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *b    = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float buf[64];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) buf[j] = (xi[j] - mean[j]) / std[j];
        // Haar wavelet
        haar_transform(buf);
        // Linear classifier
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < d; j++) {
            float v = buf[j];
            scores[0] += v * W[(long)j * C + 0];
            scores[1] += v * W[(long)j * C + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```