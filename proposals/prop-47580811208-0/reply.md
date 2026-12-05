```hypothesis
Family: label-localpoly. 8x8 digit images have strong local spatial correlations (strokes, corners) that linear models miss. Adding 210 spatially-adjacent pairwise products (horizontal, vertical, both diagonals) to the 64 pixels yields 274 features. A linear model on these normalized features should exceed label-linear's 0.9613 dev accuracy with only ~3k ops/item (similar CPU cost). Failure: dev accuracy ≤ 0.962.
```
```python
"""label-localpoly: linear model on 64 pixels + 210 adjacent pairwise products (8x8 grid).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x504F4C32, d, npairs, C, fdim; float32 mean[fdim], std[fdim], W[fdim][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

# 8x8 grid, row-major indices 0..63. Adjacent pairs: horiz, vert, diag-down-right, diag-down-left.
PAIRS = []
for r in range(8):
    for c in range(7):
        PAIRS.append((r*8 + c, r*8 + c + 1))           # horizontal
for r in range(7):
    for c in range(8):
        PAIRS.append((r*8 + c, (r+1)*8 + c))           # vertical
for r in range(7):
    for c in range(7):
        PAIRS.append((r*8 + c, (r+1)*8 + c + 1))       # diagonal down-right
for r in range(7):
    for c in range(1, 8):
        PAIRS.append((r*8 + c, (r+1)*8 + c - 1))       # diagonal down-left
assert len(PAIRS) == 210
D = 64
NPAIRS = 210
FDIM = D + NPAIRS  # 274
MAGIC = 0x504F4C32  # 'POL2'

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
    n = X.shape[0]
    assert X.shape[1] == D

    # Build features: 64 pixels + 210 products
    F = np.empty((n, FDIM), dtype=np.float32)
    F[:, :D] = X.astype(np.float32)
    for idx, (i, j) in enumerate(PAIRS):
        F[:, D + idx] = X[:, i].astype(np.float32) * X[:, j].astype(np.float32)

    # Normalize per feature
    mean = F.mean(axis=0).astype(np.float32)
    std = F.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Znorm = (F - mean) / std  # (n, FDIM)

    # Linear model with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (FDIM, C)) * math.sqrt(6.0 / FDIM)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Znorm[idx], y[idx]
            # Softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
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

    # Save weights
    out = struct.pack("<5i", MAGIC, D, NPAIRS, C, FDIM)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-localpoly inference: ./infer weights.bin in.rec N
 * Input: 64 bytes (8x8 pixels). Features: 64 pixels + 210 adjacent pairwise products.
 * Linear model on normalized features. Output: 1 byte class (argmax). */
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

/* 8x8 adjacent pairs: horiz(56), vert(56), diag-dr(49), diag-dl(49) = 210 total */
static const uint8_t PAIRS[210][2] = {
    /* horizontal */
    {0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},
    {8,9},{9,10},{10,11},{11,12},{12,13},{13,14},{14,15},
    {16,17},{17,18},{18,19},{19,20},{20,21},{21,22},{22,23},
    {24,25},{25,26},{26,27},{27,28},{28,29},{29,30},{30,31},
    {32,33},{33,34},{34,35},{35,36},{36,37},{37,38},{38,39},
    {40,41},{41,42},{42,43},{43,44},{44,45},{45,46},{46,47},
    {48,49},{49,50},{50,51},{51,52},{52,53},{53,54},{54,55},
    {56,57},{57,58},{58,59},{59,60},{60,61},{61,62},{62,63},
    /* vertical */
    {0,8},{1,9},{2,10},{3,11},{4,12},{5,13},{6,14},{7,15},
    {8,16},{9,17},{10,18},{11,19},{12,20},{13,21},{14,22},{15,23},
    {16,24},{17,25},{18,26},{19,27},{20,28},{21,29},{22,30},{23,31},
    {24,32},{25,33},{26,34},{27,35},{28,36},{29,37},{30,38},{31,39},
    {32,40},{33,41},{34,42},{35,43},{36,44},{37,45},{38,46},{39,47},
    {40,48},{41,49},{42,50},{43,51},{44,52},{45,53},{46,54},{47,55},
    {48,56},{49,57},{50,58},{51,59},{52,60},{53,61},{54,62},{55,63},
    /* diagonal down-right */
    {0,9},{1,10},{2,11},{3,12},{4,13},{5,14},{6,15},
    {8,17},{9,18},{10,19},{11,20},{12,21},{13,22},{14,23},
    {16,25},{17,26},{18,27},{19,28},{20,29},{21,30},{22,31},
    {24,33},{25,34},{26,35},{27,36},{28,37},{29,38},{30,39},
    {32,41},{33,42},{34,43},{35,44},{36,45},{37,46},{38,47},
    {40,49},{41,50},{42,51},{43,52},{44,53},{45,54},{46,55},
    {48,57},{49,58},{50,59},{51,60},{52,61},{53,62},{54,63},
    /* diagonal down-left */
    {1,8},{2,9},{3,10},{4,11},{5,12},{6,13},{7,14},
    {9,16},{10,17},{11,18},{12,19},{13,20},{14,21},{15,22},
    {17,24},{18,25},{19,26},{20,27},{21,28},{22,29},{23,30},
    {25,32},{26,33},{27,34},{28,35},{29,36},{30,37},{31,38},
    {33,40},{34,41},{35,42},{36,43},{37,44},{38,45},{39,46},
    {41,48},{42,49},{43,50},{44,51},{45,52},{46,53},{47,54},
    {49,56},{50,57},{51,58},{52,59},{53,60},{54,61},{55,62}
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], npairs = hd[2], C = hd[3], fdim = hd[4];
    if (d != 64 || npairs != 210 || C < 1 || C > 256 || fdim != 274) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + (long)fdim * 2 * 4 + (long)fdim * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std = mean + fdim;
    const float *W = std + fdim;
    const float *b = W + (long)fdim * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * fdim);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* pixels */
        for (int j = 0; j < d; j++) {
            feat[j] = ((float)xi[j] - mean[j]) / std[j];
        }
        /* pairwise products */
        for (int p = 0; p < npairs; p++) {
            int a = PAIRS[p][0], b2 = PAIRS[p][1];
            float prod = (float)xi[a] * (float)xi[b2];
            int idx = d + p;
            feat[idx] = (prod - mean[idx]) / std[idx];
        }

        /* linear scores */
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < fdim; f++) {
            float fv = feat[f];
            const float *wrow = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += fv * wrow[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```