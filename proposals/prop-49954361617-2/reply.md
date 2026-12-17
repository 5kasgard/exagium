```hypothesis
Family: label-diff-linear. A linear model on raw bytes plus first and second differences (189 features total).
Why: Anomalies are local perturbations (spikes, level shifts, frequency changes) in a smooth sinusoid; differences amplify these
  while suppressing the common low-frequency signal. A linear model on raw bytes cannot easily separate signal from anomaly.
Failure: If dev accuracy does not exceed label-linear, the anomalies are either not localized in difference space or the linear
  model on raw bytes already captures them via positional weights.
```

```python
"""label-diff-linear: linear model on raw bytes + first/second differences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: uint32 magic 0x4449464C ("DIFL"), int32 d_raw, d_diff1, d_diff2, C;
float32 mean[189], std[189], weight[C][189], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4449464C  # "DIFL" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d_raw = X.shape
    d_diff1 = d_raw - 1
    d_diff2 = d_raw - 2
    D = d_raw + d_diff1 + d_diff2  # 189

    # Build feature matrix: raw, diff1, diff2
    Xf = X.astype(np.float32)
    diff1 = Xf[:, 1:] - Xf[:, :-1]
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    Z = np.concatenate([Xf, diff1, diff2], axis=1)  # (n, D)

    # Standardize per feature
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    rng = np.random.default_rng(SEED)
    # Linear model: W[D, C], b[C]
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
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
            G = (P / len(yy)).astype(np.float32)  # (B, C)
            grad_W = z.T @ G + L2 * W
            grad_b = G.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    out = struct.pack("<5i", MAGIC, d_raw, d_diff1, d_diff2, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one-byte class per record. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x4449464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_raw = hd[1], d_diff1 = hd[2], d_diff2 = hd[3], C = hd[4];
    if (d_raw != 64 || d_diff1 != 63 || d_diff2 != 62 || C != 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    int D = d_raw + d_diff1 + d_diff2;  // 189
    size_t expected = 20 + (size_t)D * 4 * 2 + (size_t)C * 4 * (D + 1);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + D;
    const float *W = std + D;
    const float *b = W + (size_t)C * D;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[189];
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d_raw) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d_raw); return 3; }

        // raw features
        for (int j = 0; j < d_raw; j++) feat[j] = (float)xi[j];
        // first differences
        for (int j = 0; j < d_diff1; j++) feat[d_raw + j] = (float)xi[j+1] - (float)xi[j];
        // second differences
        for (int j = 0; j < d_diff2; j++) feat[d_raw + d_diff1 + j] = feat[d_raw + j + 1] - feat[d_raw + j];

        // standardize and compute scores
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int j = 0; j < D; j++) {
            float f = (feat[j] - mean[j]) / std[j];
            for (int c = 0; c < C; c++) score[c] += f * W[(size_t)c * D + j];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```