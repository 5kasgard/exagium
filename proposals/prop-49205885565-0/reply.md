```hypothesis
Family: label-poly (polynomial feature expansion + linear model).
Why: Optdigits 8x8 pixels have strong spatial correlations; 4-connected pairwise products capture stroke junctions and curvature missed by linear models. Adds only 112 features (176 total), keeping inference fast (~3k Ir/item) and weights small (~7.6 KB).
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or Ir/item > 10000.
```
```python
"""Polynomial feature expansion (4-connected pairs) + linear model for optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Exports: magic, d, C, n_feat; float32 mean[d], std[d], W[n_feat][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-2, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]
    assert d == 64, "Expected 64 bytes for 8x8"
    # Verify all features are ordinal (as per optdigits card)
    for t in card["input"]["types"]:
        assert t == "ordinal", "label-poly requires ordinal features"

    rng = np.random.default_rng(SEED)

    # Z-score normalization
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # [n, 64]

    # Polynomial features: linear + 4-connected pairs (right, down)
    n = Xn.shape[0]
    pairs = []
    for r in range(8):
        for c in range(8):
            idx = r * 8 + c
            if c < 7:  # right neighbor
                pairs.append((idx, idx + 1))
            if r < 7:  # down neighbor
                pairs.append((idx, idx + 8))
    n_pairs = len(pairs)  # 112
    n_feat = d + n_pairs  # 176

    # Build feature matrix
    Z = np.zeros((n, n_feat), dtype=np.float32)
    Z[:, :d] = Xn.astype(np.float32)
    for p, (i, j) in enumerate(pairs):
        Z[:, d + p] = Xn[:, i] * Xn[:, j]

    # Initialize weights (Xavier)
    W = (rng.uniform(-1, 1, (n_feat, C)) * math.sqrt(6.0 / n_feat)).astype(np.float32)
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
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)

            grad_W = z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grads = [grad_W, grad_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 'POLY' = 0x594C4F50 (little-endian)
    magic = 0x594C4F50
    out = struct.pack("<4i", magic, d, C, n_feat)
    out += mean.astype(np.float32).tobytes()
    out += std.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += b.astype(np.float32).tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Polynomial feature expansion (4-connected pairs) + linear model for optdigits.
 * ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte, the argmax class (first max wins). */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x594C4F50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], n_feat = hd[3];
    if (d != 64 || C != 10 || n_feat != 176) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16 + 4L * (d + d + (long)n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    float *mean = (float *)(hd + 4);
    float *std = mean + d;
    float *W = std + d;
    float *b = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *scores = malloc(sizeof(float) * C);

    /* 4-connected pairs for 8x8 (right, down) */
    int pairs[112][2];
    int pidx = 0;
    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 8; c++) {
            int idx = r * 8 + c;
            if (c < 7) { pairs[pidx][0] = idx; pairs[pidx][1] = idx + 1; pidx++; }
            if (r < 7) { pairs[pidx][0] = idx; pairs[pidx][1] = idx + 8; pidx++; }
        }
    }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Normalize and linear features */
        for (int j = 0; j < d; j++) {
            feat[j] = (xi[j] - mean[j]) / std[j];
        }
        /* Pairwise features */
        for (int p = 0; p < 112; p++) {
            feat[d + p] = feat[pairs[p][0]] * feat[pairs[p][1]];
        }

        /* Scores = b + feat @ W */
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < n_feat; f++) {
            float fv = feat[f];
            const float *w = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += fv * w[c];
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```