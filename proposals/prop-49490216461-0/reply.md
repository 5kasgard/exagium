```hypothesis
Family: label-poly2local (degree-2 polynomial with local spatial interactions).
Why: Optdigits 8x8 pixels have strong spatial correlations; adding squared terms and neighbor products captures curvature and edge information that a linear model misses, while keeping feature count low (240 vs 64) for fast inference.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or instructions/item > 2× label-linear.
```

```python
"""label-poly2local: linear model on expanded features (z, z^2, neighbor products) for 8x8 ordinal inputs.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exports: magic 0x504F4C32, d, num_features, C; float32 mean[d], inv_std[d], weights[num_features*C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C32  # "POL2"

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
    assert d == 64  # 8x8

    rng = np.random.default_rng(SEED)

    # z-scoring per pixel
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    inv_std = 1.0 / std
    Z = (X.astype(np.float32) - mean) * inv_std  # (n, d)

    # neighbor pairs for 8x8 grid (horizontal + vertical)
    pairs = []
    for r in range(8):
        for c in range(7):
            pairs.append((r*8+c, r*8+c+1))
    for r in range(7):
        for c in range(8):
            pairs.append((r*8+c, (r+1)*8+c))
    num_pairs = len(pairs)  # 112
    num_features = d + d + num_pairs  # 64 + 64 + 112 = 240

    # Build expanded feature matrix
    n = X.shape[0]
    Z_exp = np.empty((n, num_features), dtype=np.float32)
    Z_exp[:, :d] = Z
    Z_exp[:, d:2*d] = Z * Z
    for idx, (i, j) in enumerate(pairs):
        Z_exp[:, 2*d + idx] = Z[:, i] * Z[:, j]

    # Initialize weights
    k = num_features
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
            z, yy = Z_exp[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            G = (P / len(yy)).astype(np.float32)  # (batch, C)
            grad_W = z.T @ G + L2 * W
            grad_b = G.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    out = struct.pack("<4i", MAGIC, d, num_features, C)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-poly2local inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (8x8 pixels 0..16). Output: one byte class 0..9 per record. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

/* 8x8 neighbor pairs: horizontal then vertical */
static const int pairs[112][2] = {
    {0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},
    {8,9},{9,10},{10,11},{11,12},{12,13},{13,14},{14,15},
    {16,17},{17,18},{18,19},{19,20},{20,21},{21,22},{22,23},
    {24,25},{25,26},{26,27},{27,28},{28,29},{29,30},{30,31},
    {32,33},{33,34},{34,35},{35,36},{36,37},{37,38},{38,39},
    {40,41},{41,42},{42,43},{43,44},{44,45},{45,46},{46,47},
    {48,49},{49,50},{50,51},{51,52},{52,53},{53,54},{54,55},
    {56,57},{57,58},{58,59},{59,60},{60,61},{61,62},{62,63},
    {0,8},{1,9},{2,10},{3,11},{4,12},{5,13},{6,14},{7,15},
    {8,16},{9,17},{10,18},{11,19},{12,20},{13,21},{14,22},{15,23},
    {16,24},{17,25},{18,26},{19,27},{20,28},{21,29},{22,30},{23,31},
    {24,32},{25,33},{26,34},{27,35},{28,36},{29,37},{30,38},{31,39},
    {32,40},{33,41},{34,42},{35,43},{36,44},{37,45},{38,46},{39,47},
    {40,48},{41,49},{42,50},{43,51},{44,52},{45,53},{46,54},{47,55},
    {48,56},{49,57},{50,58},{51,59},{52,60},{53,61},{54,62},{55,63}
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], num_features = hd[2], C = hd[3];
    if (d != 64 || num_features != 240 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (d + d + (long)num_features * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + d;
    const float *weights = inv_std + d;
    const float *bias = weights + (long)num_features * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64], features[240], scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) * inv_std[j];
        }
        /* original */
        for (int j = 0; j < d; j++) features[j] = z[j];
        /* squares */
        for (int j = 0; j < d; j++) features[d + j] = z[j] * z[j];
        /* neighbor products */
        for (int p = 0; p < 112; p++) {
            features[2*d + p] = z[pairs[p][0]] * z[pairs[p][1]];
        }
        /* scores = bias + features * weights */
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int f = 0; f < num_features; f++) {
            float fv = features[f];
            const float *w = weights + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += fv * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```