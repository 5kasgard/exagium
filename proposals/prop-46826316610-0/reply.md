```hypothesis
Family: label-grid (pairwise grid model). Quantize 8x8 pixels to 4 levels; learn unary + horizontal/vertical pairwise potentials for each class. Captures local stroke topology ignored by label-linear. Adds ~2.7x lookup ops (176 vs 64 per class) for ~14k Ir/item. Fails if dev accuracy ≤ label-linear (0.961) or Ir/item > 20k.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
Q_LEVELS = 4
Q_BOUNDS = [4, 8, 12]  # 0-3, 4-7, 8-11, 12-16


def quantize(v):
    return np.searchsorted(Q_BOUNDS, v, side="right").astype(np.uint8)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_raw.shape
    assert d == 64

    Xq = quantize(X_raw)  # (n, 64) in 0..3

    # Feature indices: unary 64*4, horiz 56*16, vert 56*16
    unary_dim = 64 * 4
    horiz_dim = 56 * 16
    vert_dim = 56 * 16
    feat_dim = unary_dim + horiz_dim + vert_dim

    Z = np.zeros((n, feat_dim), dtype=np.float32)

    # Unary features
    for i in range(64):
        Z[np.arange(n), i * 4 + Xq[:, i]] = 1.0

    # Horizontal pairwise (row-major: 8 rows, 7 pairs per row)
    hidx = 0
    for r in range(8):
        for c in range(7):
            i1 = r * 8 + c
            i2 = r * 8 + c + 1
            pair_idx = Xq[:, i1] * 4 + Xq[:, i2]  # 0..15
            Z[np.arange(n), unary_dim + hidx * 16 + pair_idx] = 1.0
            hidx += 1
    assert hidx == 56

    # Vertical pairwise (7 rows, 8 pairs per row)
    vidx = 0
    for r in range(7):
        for c in range(8):
            i1 = r * 8 + c
            i2 = (r + 1) * 8 + c
            pair_idx = Xq[:, i1] * 4 + Xq[:, i2]
            Z[np.arange(n), unary_dim + horiz_dim + vidx * 16 + pair_idx] = 1.0
            vidx += 1
    assert vidx == 56

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (feat_dim, C)) * math.sqrt(6.0 / feat_dim)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export as lookup tables: unary[64][4][C], horiz[56][16][C], vert[56][16][C], bias[C]
    unary_T = W[:unary_dim].reshape(64, 4, C).astype(np.float32)
    horiz_T = W[unary_dim:unary_dim + horiz_dim].reshape(56, 16, C).astype(np.float32)
    vert_T = W[unary_dim + horiz_dim:].reshape(56, 16, C).astype(np.float32)
    bias = b.astype(np.float32)

    magic = 0x47524944  # "GRID"
    hdr = struct.pack("<4i", magic, d, C, Q_LEVELS)
    out = hdr + unary_T.tobytes() + horiz_T.tobytes() + vert_T.tobytes() + bias.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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

static inline uint8_t quantize(uint8_t v) {
    if (v < 4) return 0;
    if (v < 8) return 1;
    if (v < 12) return 2;
    return 3;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x47524944) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], Q = hd[3];
    if (d != 64 || C < 1 || C > 256 || Q != 4) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16L + 4L * ((long)64 * 4 * C + (long)56 * 16 * C + (long)56 * 16 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *unary = (const float *)(hd + 4);
    const float *horiz = unary + 64 * 4 * C;
    const float *vert = horiz + 56 * 16 * C;
    const float *bias = vert + 56 * 16 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    uint8_t q[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < 64; j++) q[j] = quantize(xi[j]);

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        // Unary
        for (int j = 0; j < 64; j++) {
            const float *t = unary + ((long)j * 4 + q[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += t[c];
        }
        // Horizontal pairwise (row-major)
        int hp = 0;
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 7; c++) {
                int i1 = r * 8 + c;
                int i2 = r * 8 + c + 1;
                int pidx = q[i1] * 4 + q[i2];
                const float *t = horiz + ((long)hp * 16 + pidx) * C;
                for (int c = 0; c < C; c++) scores[c] += t[c];
                hp++;
            }
        }
        // Vertical pairwise
        int vp = 0;
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 8; c++) {
                int i1 = r * 8 + c;
                int i2 = (r + 1) * 8 + c;
                int pidx = q[i1] * 4 + q[i2];
                const float *t = vert + ((long)vp * 16 + pidx) * C;
                for (int c = 0; c < C; c++) scores[c] += t[c];
                vp++;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```