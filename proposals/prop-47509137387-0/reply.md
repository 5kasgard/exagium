```hypothesis
Family: label-pairwise (linear + local pairwise interactions on 8x8 grid).
Why: Optdigits pixels exhibit strong local correlation (strokes); products of adjacent z-scored pixels capture oriented edge information that a purely linear model misses.
Cost: ~2300 ops/item (linear 640 + 112 pairs × 10 classes × 2 FMA) → ~3.5× label-linear instructions, well under 10k Ir/item.
Failure: If dev accuracy ≤ 0.9613 (label-linear) or Ir/item > 15000, the added complexity is not justified.
```
```python
"""label-pairwise: linear + adjacent-pixel pairwise interactions for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x50414952, d, P, C; float32 z_table[d][256], linear_table[d][256][C],
uint8 pairs[P][2], float32 pair_weights[P][C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-3, 64, 600000, 100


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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64

    # 4-neighbor pairs on 8x8 grid
    pairs = []
    for r in range(8):
        for c in range(8):
            idx = r * 8 + c
            if c + 1 < 8:
                pairs.append((idx, idx + 1))
            if r + 1 < 8:
                pairs.append((idx, idx + 8))
    P = len(pairs)  # 112
    pairs = np.array(pairs, dtype=np.uint8)

    rng = np.random.default_rng(SEED)

    # Z-score per pixel on full train
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    # Pairwise features
    Z_pair = np.empty((X.shape[0], P), dtype=np.float32)
    for p, (i, j) in enumerate(pairs):
        Z_pair[:, p] = Z[:, i] * Z[:, j]

    # Combined features [Z, Z_pair]
    Feat = np.concatenate([Z, Z_pair], axis=1).astype(np.float32)  # (n, 176)
    k = Feat.shape[1]

    # Logistic regression with Adam
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = Feat.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            f, yy = Feat[idx], y[idx]
            # Softmax gradient
            S = f @ W + b
            S -= S.max(axis=1, keepdims=True)
            P_ = np.exp(S)
            P_ /= P_.sum(axis=1, keepdims=True)
            P_[np.arange(len(yy)), yy] -= 1.0
            G = (P_ / len(yy)).astype(np.float32)
            # Gradients
            gW = f.T @ G + L2 * W
            gb = G.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Split weights
    W_lin = W[:d]          # (64, 10)
    W_pair = W[d:]         # (112, 10)

    # Build lookup tables
    # z_table[j][v] = (v - mu[j]) / sd[j]
    z_table = ((np.arange(256, dtype=np.float32) - mu[:, None]) / sd[:, None]).astype(np.float32)  # (64, 256)
    # linear_table[j][v][c] = W_lin[j, c] * z_table[j, v]
    linear_table = (W_lin[:, None, :] * z_table[:, :, None]).astype(np.float32)  # (64, 256, 10)

    # Pack weights
    magic = 0x50414952  # 'PAIR'
    header = struct.pack("<4i", magic, d, P, C)
    out = bytearray()
    out += header
    out += z_table.astype("<f4").tobytes()
    out += linear_table.astype("<f4").tobytes()
    out += pairs.tobytes()
    out += W_pair.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-pairwise inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9.
 * Weights format: magic 0x50414952, d=64, P=112, C=10;
 * float32 z_table[d*256], linear_table[d*256*C], uint8 pairs[P*2], float32 pair_weights[P*C]. */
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
    if (nw < 16 || hd[0] != 0x50414952) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d != 64 || P != 112 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L
        + 4L * d * 256                   // z_table
        + 4L * d * 256 * C               // linear_table
        + 2L * P                         // pairs
        + 4L * P * C;                    // pair_weights
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *z_table = (const float *)(hd + 4);
    const float *linear_table = z_table + d * 256;
    const uint8_t *pairs = (const uint8_t *)(linear_table + d * 256 * C);
    const float *pair_weights = (const float *)(pairs + 2 * P);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part via lookup table
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            const float *row = linear_table + (j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += row[c];
        }

        // Pairwise part
        for (int p = 0; p < P; p++) {
            uint8_t j = pairs[2 * p];
            uint8_t k_ = pairs[2 * p + 1];
            float zj = z_table[j * 256 + xi[j]];
            float zk = z_table[k_ * 256 + xi[k_]];
            float prod = zj * zk;
            const float *pw = pair_weights + p * C;
            for (int c = 0; c < C; c++) scores[c] += pw[c] * prod;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```