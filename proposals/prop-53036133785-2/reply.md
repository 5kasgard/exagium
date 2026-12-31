```hypothesis
Propose "difflinear": augment the 64 raw bytes with 63 first-difference features (quantized to 8 bits) and train a logistic regression via per-feature lookup tables. Spikes and level shifts produce large differences, so this should capture anomalies better than raw bytes alone, improving on label-linear's 0.9695 dev accuracy while keeping inference fast (≈127*256*2 floats vs 64*256*2). If dev accuracy does not exceed 0.975, the feature set is insufficient.
```

```python
"""difflinear: logistic regression on raw bytes + first differences (quantized to 256 levels).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x44464C31, d=127, H=0, C=2; float32 T[d][256][C], b1[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44464C31  # 'DFL1'
D_RAW = 64
D_DIFF = 63
D_FEAT = D_RAW + D_DIFF  # 127
H = 0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D_RAW)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_raw.shape[0]

    # Compute first differences and quantize to 0..255
    # diff = x[i+1] - x[i] in [-255, 255] -> q = (diff + 255) // 2 in [0, 255]
    diff = X_raw[:, 1:].astype(np.int16) - X_raw[:, :-1].astype(np.int16)
    diff_q = ((diff + 255) // 2).astype(np.uint8)  # shape (n, 63)

    # Feature matrix: 127 features, each 0..255
    X_feat = np.concatenate([X_raw, diff_q], axis=1)  # (n, 127)

    rng = np.random.default_rng(SEED)

    # Per-feature ordinal encoding: z-score each feature over training set
    enc = []
    for j in range(D_FEAT):
        v = X_feat[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256, dtype=np.float64) - mu) / sd)[:, None])  # (256,1)

    # Build design matrix Z (n, D_FEAT)
    Z = np.concatenate([E[X_feat[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

    # Linear model: W1 (D_FEAT, C), b1 (C,)
    W1 = np.zeros((D_FEAT, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W1 + b1
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)  # (B, C)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build lookup tables T[j][v] = enc[j][v] * W1[j]  -> shape (D_FEAT, 256, C)
    T = np.empty((D_FEAT, 256, C), dtype=np.float32)
    for j in range(D_FEAT):
        T[j] = (enc[j].astype(np.float32) @ W1[j:j+1, :]).astype(np.float32)  # (256, C)

    # Write weights.bin
    out = struct.pack("<4i", MAGIC, D_FEAT, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* difflinear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic 0x44464C31, d=127, H=0, C=2; float32 T[127][256][2], b1[2]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 127 || H != 0 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * d * 256 * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Initialize accumulator with bias
        acc[0] = b1[0]; acc[1] = b1[1];

        // Raw bytes (features 0..63)
        for (int j = 0; j < 64; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            acc[0] += t[0]; acc[1] += t[1];
        }

        // First differences (features 64..126)
        for (int j = 0; j < 63; j++) {
            int diff = (int)xi[j + 1] - (int)xi[j];          // -255..255
            int q = (diff + 255) >> 1;                       // 0..255
            if (q < 0) q = 0; else if (q > 255) q = 255;
            const float *t = T + ((long)(64 + j) * 256 + q) * C;
            acc[0] += t[0]; acc[1] += t[1];
        }

        unsigned char best = (acc[1] > acc[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```