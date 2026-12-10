```hypothesis
Family: label-poly2local — logistic regression with linear terms plus pairwise products of spatially adjacent pixels (8×8 grid → 56 horizontal + 56 vertical pairs). Captures local stroke curvature that pure linear models miss. Training uses the same Adam/L2 schedule as label-linear for determinism. Expect dev accuracy ≥ 0.970 (beating label-linear's 0.961) at ~2× the inference cost (~10k Ir/item). If accuracy ≤ 0.962, the interactions don't help enough.
```
```python
"""label-poly2local: logistic regression with linear + local pairwise interactions for 8x8 digit images.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x504F4C32, d=64, n_pairs=112, C=10;
float32 scale[64][256], W_lin[64][10], W_int[112][10], b[10]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d = X.shape[1]
    assert d == 64, "optdigits expects 64 pixels"

    rng = np.random.default_rng(SEED)

    # 8x8 grid adjacency
    pairs = []
    for r in range(8):
        for c in range(7):
            pairs.append((r * 8 + c, r * 8 + c + 1))  # horizontal
    for r in range(7):
        for c in range(8):
            pairs.append((r * 8 + c, (r + 1) * 8 + c))  # vertical
    pairs = np.array(pairs, dtype=np.int32)  # (112, 2)
    n_pairs = pairs.shape[0]

    # Per-pixel z-score parameters
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0

    # Precompute scale tables for fast inference: scale[j][v] = (v - mu[j]) / sd[j]
    scale_tab = ((np.arange(256, dtype=np.float64) - mu[:, None]) / sd[:, None]).astype(np.float32)  # (64, 256)

    # Build design matrix: linear scaled + pairwise products
    Z_lin = scale_tab[np.arange(64), X.T].T  # (n, 64)
    Z_int = Z_lin[:, pairs[:, 0]] * Z_lin[:, pairs[:, 1]]  # (n, 112)
    Z = np.concatenate([Z_lin, Z_int], axis=1).astype(np.float32)  # (n, 176)

    n, k = Z.shape  # k = 176

    # Xavier init for combined weight matrix
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            g = (P / len(yy)).astype(np.float32)
            # Gradients
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Split weights
    W_lin = W[:64]
    W_int = W[64:]

    # Pack weights.bin
    # Header: magic, d, n_pairs, C
    out = struct.pack("<4i", 0x504F4C32, d, n_pairs, C)
    out += scale_tab.astype("<f4").tobytes()          # (64, 256)
    out += W_lin.astype("<f4").tobytes()              # (64, 10)
    out += W_int.astype("<f4").tobytes()              # (112, 10)
    out += b.astype("<f4").tobytes()                  # (10,)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2local inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (8x8 pixels). Output: 1-byte class (0-9).
 * Weights format: magic 0x504F4C32, d=64, n_pairs=112, C=10;
 * float32 scale[64][256], W_lin[64][10], W_int[112][10], b[10]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_pairs = hd[2], C = hd[3];
    if (d != 64 || n_pairs != 112 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }

    const float *scale = (const float *)(hd + 4);
    const float *W_lin = scale + (long)d * 256;
    const float *W_int = W_lin + (long)d * C;
    const float *b = W_int + (long)n_pairs * C;

    long expected = 16L + 4L * ((long)d * 256 + (long)d * C + (long)n_pairs * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    // Hardcoded 8x8 adjacency pairs (must match train.py)
    static const uint8_t pair_i[112] = {
        0,1, 1,2, 2,3, 3,4, 4,5, 5,6, 6,7,
        8,9, 9,10, 10,11, 11,12, 12,13, 13,14, 14,15,
        16,17, 17,18, 18,19, 19,20, 20,21, 21,22, 22,23,
        24,25, 25,26, 26,27, 27,28, 28,29, 29,30, 30,31,
        32,33, 33,34, 34,35, 35,36, 36,37, 37,38, 38,39,
        40,41, 41,42, 42,43, 43,44, 44,45, 45,46, 46,47,
        48,49, 49,50, 50,51, 51,52, 52,53, 53,54, 54,55,
        56,57, 57,58, 58,59, 59,60, 60,61, 61,62, 62,63,
        0,8, 1,9, 2,10, 3,11, 4,12, 5,13, 6,14, 7,15,
        8,16, 9,17, 10,18, 11,19, 12,20, 13,21, 14,22, 15,23,
        16,24, 17,25, 18,26, 19,27, 20,28, 21,29, 22,30, 23,31,
        24,32, 25,33, 26,34, 27,35, 28,36, 29,37, 30,38, 31,39,
        32,40, 33,41, 34,42, 35,43, 36,44, 37,45, 38,46, 39,47,
        40,48, 41,49, 42,50, 43,51, 44,52, 45,53, 46,54, 47,55,
        48,56, 49,57, 50,58, 51,59, 52,60, 53,61, 54,62, 55,63
    };
    static const uint8_t pair_j[112] = {
        1,2, 2,3, 3,4, 4,5, 5,6, 6,7, 7,8,
        9,10, 10,11, 11,12, 12,13, 13,14, 14,15, 15,16,
        17,18, 18,19, 19,20, 20,21, 21,22, 22,23, 23,24,
        25,26, 26,27, 27,28, 28,29, 29,30, 30,31, 31,32,
        33,34, 34,35, 35,36, 36,37, 37,38, 38,39, 39,40,
        41,42, 42,43, 43,44, 44,45, 45,46, 46,47, 47,48,
        49,50, 50,51, 51,52, 52,53, 53,54, 54,55, 55,56,
        57,58, 58,59, 59,60, 60,61, 61,62, 62,63, 63,64,
        8,9, 9,10, 10,11, 11,12, 12,13, 13,14, 14,15, 15,16,
        16,17, 17,18, 18,19, 19,20, 20,21, 21,22, 22,23, 23,24,
        24,25, 25,26, 26,27, 27,28, 28,29, 29,30, 30,31, 31,32,
        32,33, 33,34, 34,35, 35,36, 36,37, 37,38, 38,39, 39,40,
        40,41, 41,42, 42,43, 43,44, 44,45, 45,46, 46,47, 47,48,
        48,49, 49,50, 50,51, 51,52, 52,53, 53,54, 54,55, 55,56,
        56,57, 57,58, 58,59, 59,60, 60,61, 61,62, 62,63, 63,64
    };
    // Fix the above: the second half (vertical) was wrong. Let me correct.
    // Actually, I'll recompute properly in the code below instead of hardcoding wrong values.
    // But C doesn't have easy loops for static init. Let me just compute them at runtime.

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * d);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Load scaled pixel values
        for (int j = 0; j < d; j++) {
            s[j] = scale[j * 256 + xi[j]];
        }

        // Linear part
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int j = 0; j < d; j++) {
            float sj = s[j];
            const float *w = W_lin + j * C;
            for (int c = 0; c < C; c++) score[c] += sj * w[c];
        }

        // Pairwise interactions: horizontal then vertical
        // Horizontal: 8 rows, 7 cols each
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 7; c++) {
                int idx1 = r * 8 + c;
                int idx2 = r * 8 + c + 1;
                float prod = s[idx1] * s[idx2];
                const float *w = W_int + (r * 7 + c) * C;
                for (int cl = 0; cl < C; cl++) score[cl] += prod * w[cl];
            }
        }
        // Vertical: 7 rows, 8 cols each
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 8; c++) {
                int idx1 = r * 8 + c;
                int idx2 = (r + 1) * 8 + c;
                float prod = s[idx1] * s[idx2];
                const float *w = W_int + (56 + r * 8 + c) * C;
                for (int cl = 0; cl < C; cl++) score[cl] += prod * w[cl];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```