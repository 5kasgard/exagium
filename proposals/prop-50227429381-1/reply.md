```hypothesis
Family: label-diff-linear. Anomalies (spike, level shift, frequency change) create distinct patterns in first and second differences of the sinusoidal signal. A linear model on raw bytes (label-linear) must implicitly learn these differential patterns; providing them explicitly as features should improve accuracy with minimal extra compute. If dev accuracy does not exceed label-linear by at least 0.5%, the feature set is insufficient for this task.
```
```python
"""label-diff-linear: linear model on raw bytes plus first and second differences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x414E4F4D, int32 F, int32 C; float32 mean[F], std[F], weight[F*C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # "ANOM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8. Returns (n, 189) float64 features."""
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float64)  # 0..255
    # raw bytes: 64 features
    feats = [X]
    # first differences: 63 features
    diff1 = X[:, 1:] - X[:, :-1]
    feats.append(diff1)
    # second differences: 62 features
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    feats.append(diff2)
    return np.concatenate(feats, axis=1)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # Feature extraction
    Z = extract_features(X_bytes)  # (n, F)
    n, F = Z.shape

    # Normalize per feature
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z_norm = (Z - mean) / std
    Z_norm = Z_norm.astype(np.float32)

    # Linear model: weights (F, C), bias (C)
    rng = np.random.default_rng(SEED)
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
            z, yy = Z_norm[idx], y[idx]
            # Softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            # Gradients
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights.bin
    # magic, F, C
    out = struct.pack("<3i", MAGIC, F, C)
    # mean[F], std[F] as float32
    out += mean.astype(np.float32).tobytes()
    out += std.astype(np.float32).tobytes()
    # weight[F*C] row-major (feature major), bias[C]
    out += W.astype(np.float32).tobytes()
    out += b.astype(np.float32).tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C != 2 || F != 189) { fprintf(stderr, "unexpected F=%d C=%d\n", F, C); return 3; }
    size_t expected = 12 + 4L * F * 2 + 4L * F * C + 4L * C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 12);
    const float *std = mean + F;
    const float *W = std + F;
    const float *bias = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Compute features: raw (64), diff1 (63), diff2 (62)
        // raw
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // first differences
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)xi[j + 1] - (float)xi[j];
        // second differences
        for (int j = 0; j < 62; j++) feat[64 + 63 + j] = feat[64 + j + 1] - feat[64 + j];

        // Normalize and compute scores
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int f = 0; f < F; f++) {
            float val = (feat[f] - mean[f]) / std[f];
            for (int c = 0; c < C; c++) scores[c] += val * W[(long)f * C + c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```