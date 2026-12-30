```hypothesis
Family: label-diff (linear on temporal derivatives). Anomalies (spike, level shift, frequency change) create sharp signatures in first/second differences of the sinusoidal signal that a per-byte linear model misses. Expanding each 64-byte window to 189 features (original + 63 first diffs + 62 second diffs) and training logistic regression should boost accuracy. If dev accuracy does not exceed label-linear, the hypothesis fails.
```
```python
"""label-diff: logistic regression on raw bytes + first/second differences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic 0x44494646, version 1, num_features=189, num_classes=2;
float32 T[189][256][2], float32 bias[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FEAT = 189   # 64 orig + 63 diff1 + 62 diff2
NUM_CLASSES = 2
MAGIC = 0x44494646  # 'DIFF'
VERSION = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def quantize_diff(arr):
    """Clip int16 to [-128,127] and shift to 0..255."""
    return np.clip(arr, -128, 127) + 128


def extract_features(X):
    """X: (n, 64) uint8 -> (n, 189) float32 for training (unquantized)."""
    n = X.shape[0]
    feat = np.zeros((n, NUM_FEAT), dtype=np.float32)
    feat[:, :64] = X
    # first differences
    d1 = X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16)
    feat[:, 64:127] = quantize_diff(d1)
    # second differences
    d2 = X[:, 2:].astype(np.int16) - 2 * X[:, 1:-1].astype(np.int16) + X[:, :-2].astype(np.int16)
    feat[:, 127:] = quantize_diff(d2)
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Feature extraction
    F = extract_features(X)          # (n, 189) float32 (0..255)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd                # z-scored

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (NUM_FEAT, NUM_CLASSES)) * math.sqrt(6.0 / NUM_FEAT)).astype(np.float32)
    b = np.zeros(NUM_CLASSES, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)                    # (batch, C)
            gW = z.T @ grad + L2 * W                  # (feat, C)
            gb = grad.sum(axis=0)                     # (C,)
            t += 1
            # Adam update
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)

    # Precompute lookup tables T[feat][value][class] = ((v - mu)/sd) * W[feat]
    T = np.empty((NUM_FEAT, 256, NUM_CLASSES), dtype=np.float32)
    for f in range(NUM_FEAT):
        z_vals = (np.arange(256, dtype=np.float32) - mu[f]) / sd[f]
        T[f, :, 0] = z_vals * W[f, 0]
        T[f, :, 1] = z_vals * W[f, 1]

    # Write weights.bin
    header = struct.pack("<4I", MAGIC, VERSION, NUM_FEAT, NUM_CLASSES)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(T.astype("<f4").tobytes())
        f.write(b.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```
```c
/* label-diff inference: ./infer weights.bin in.rec N
 * Weights: magic 0x44494646, version 1, num_features=189, num_classes=2;
 * float32 T[189][256][2], float32 bias[2].
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static inline uint8_t quantize_diff(int v) {
    if (v < -128) v = -128;
    else if (v > 127) v = 127;
    return (uint8_t)(v + 128);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x44494646 || hd[1] != 1 || hd[2] != 189 || hd[3] != 2) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expected = 16 + 189L * 256 * 2 * 4 + 2 * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(wb + 16);
    const float *bias = T + 189L * 256 * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        score[0] = bias[0]; score[1] = bias[1];

        /* original 64 bytes */
        for (int f = 0; f < 64; f++) {
            uint8_t v = xi[f];
            const float *tf = T + (f * 256 + v) * 2;
            score[0] += tf[0]; score[1] += tf[1];
        }
        /* first differences: 63 */
        for (int f = 0; f < 63; f++) {
            int d = xi[f + 1] - xi[f];
            uint8_t v = quantize_diff(d);
            int feat_idx = 64 + f;
            const float *tf = T + (feat_idx * 256 + v) * 2;
            score[0] += tf[0]; score[1] += tf[1];
        }
        /* second differences: 62 */
        for (int f = 0; f < 62; f++) {
            int d = xi[f + 2] - 2 * xi[f + 1] + xi[f];
            uint8_t v = quantize_diff(d);
            int feat_idx = 127 + f;
            const float *tf = T + (feat_idx * 256 + v) * 2;
            score[0] += tf[0]; score[1] += tf[1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```