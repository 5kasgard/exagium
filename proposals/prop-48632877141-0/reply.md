```hypothesis
Family: label-linear-cross — linear classifier on 64 z-scored pixels plus 112 adjacent-pair products (horizontal + vertical). Digits are strokes; local pixel interactions capture edges/corners linearly. 176 features stay tiny. Beats label-linear (0.9613) if spatial structure matters; fails if cross terms add noise (dev acc ≤ 0.9613) or inference cost exceeds ~8000 Ir/item (label-mlp16 territory).
```
```python
"""label-linear-cross: linear classifier with adjacent-pixel cross features for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Input: 64 ordinal bytes (0..16). Encoding: per-pixel z-score. Features: 64 z-scored + 112 products of
horizontal/vertical neighbors. Logistic regression with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Weights: magic 0x43524F53, d=64, C=10, n_cross=112; float32 mean[64], std[64], W[176][10], b[10]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x43524F53  # 'CROS'
D, C = 64, 10
# 8x8 grid adjacency: horizontal (r,c)-(r,c+1) and vertical (r,c)-(r+1,c)
PAIRS = []
for r in range(8):
    for c in range(7):
        PAIRS.append((r*8+c, r*8+c+1))
for r in range(7):
    for c in range(8):
        PAIRS.append((r*8+c, (r+1)*8+c))
N_CROSS = len(PAIRS)  # 112
N_FEAT = D + N_CROSS   # 176


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D and card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # per-pixel z-score on training set
    Xf = X.astype(np.float64)
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Xf - mu) / sd  # (n, 64)

    # cross features: products of adjacent z-scored pixels
    Z_cross = np.empty((n, N_CROSS), dtype=np.float64)
    for k, (i, j) in enumerate(PAIRS):
        Z_cross[:, k] = Z[:, i] * Z[:, j]

    # concatenate
    Z_all = np.concatenate([Z, Z_cross], axis=1).astype(np.float32)  # (n, 176)

    # logistic regression (linear)
    W = np.zeros((N_FEAT, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_all[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, C, n_cross, mean[64], std[64], W[176][10], b[10]
    header = struct.pack("<4I", MAGIC, D, C, N_CROSS)
    body = (mu.astype("<f4").tobytes() +
            sd.astype("<f4").tobytes() +
            W.astype("<f4").tobytes() +
            b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-linear-cross inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9.
 * Weights format: uint32 magic=0x43524F53, d=64, C=10, n_cross=112;
 * float32 mean[64], std[64], W[176][10], b[10]. */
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

/* 8x8 adjacency pairs: 56 horizontal + 56 vertical = 112 */
static const uint8_t PAIR_I[112] = {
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
static const uint8_t PAIR_J[112] = {
    1,2, 2,3, 3,4, 4,5, 5,6, 6,7, 7,8,  /* wait, this is wrong - need to fix */
};
/* Actually let me recompute properly in the code instead of hardcoding two arrays */
static const uint16_t PAIRS[112] = {
    /* horizontal: (r,c) and (r,c+1) */
    0,1,   1,2,   2,3,   3,4,   4,5,   5,6,   6,7,
    8,9,   9,10,  10,11, 11,12, 12,13, 13,14, 14,15,
    16,17, 17,18, 18,19, 19,20, 20,21, 21,22, 22,23,
    24,25, 25,26, 26,27, 27,28, 28,29, 29,30, 30,31,
    32,33, 33,34, 34,35, 35,36, 36,37, 37,38, 38,39,
    40,41, 41,42, 42,43, 43,44, 44,45, 45,46, 46,47,
    48,49, 49,50, 50,51, 51,52, 52,53, 53,54, 54,55,
    56,57, 57,58, 58,59, 59,60, 60,61, 61,62, 62,63,
    /* vertical: (r,c) and (r+1,c) */
    0,8,   1,9,   2,10,  3,11,  4,12,  5,13,  6,14,  7,15,
    8,16,  9,17,  10,18, 11,19, 12,20, 13,21, 14,22, 15,23,
    16,24, 17,25, 18,26, 19,27, 20,28, 21,29, 22,30, 23,31,
    24,32, 25,33, 26,34, 27,35, 28,36, 29,37, 30,38, 31,39,
    32,40, 33,41, 34,42, 35,43, 36,44, 37,45, 38,46, 39,47,
    40,48, 41,49, 42,50, 43,51, 44,52, 45,53, 46,54, 47,55,
    48,56, 49,57, 50,58, 51,59, 52,60, 53,61, 54,62, 55,63
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x43524F53 || hdr[1] != 64 || hdr[2] != 10 || hdr[3] != 112) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    int d = hdr[1], C = hdr[2], n_cross = hdr[3];
    int n_feat = d + n_cross;  // 176
    size_t expected = 16 + (size_t)d * 4 * 2 + (size_t)n_feat * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 16);
    const float *std  = mean + d;
    const float *W    = std + d;           // [176][10]
    const float *b    = W + (size_t)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* z-score the 64 pixels */
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }

        /* compute scores = b + sum_j z_j * W[j] + sum_cross z_i*z_j * W[cross_idx] */
        for (int c = 0; c < C; c++) scores[c] = b[c];
        /* original features */
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            const float *wj = W + (size_t)j * C;
            for (int c = 0; c < C; c++) scores[c] += zj * wj[c];
        }
        /* cross features */
        for (int p = 0; p < n_cross; p++) {
            uint16_t pair = PAIRS[p];
            uint8_t ii = pair & 0xFF;
            uint8_t jj = pair >> 8;
            float cross = z[ii] * z[jj];
            const float *wp = W + (size_t)(d + p) * C;
            for (int c = 0; c < C; c++) scores[c] += cross * wp[c];
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```