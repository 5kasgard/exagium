```hypothesis
Family: label-localpoly (linear model on 64 pixels + 112 adjacent pairwise products).
Why: 8x8 digits have strong local spatial correlations; degree-2 polynomial features capture stroke interactions without hidden layers.
Failure: If dev accuracy ≤ 0.9613 (label-linear) or inference cost > 3× label-linear.
```
```python
"""label-localpoly: Linear model on 64 pixels + 112 adjacent pairwise products (4-neighborhood).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x4C50324C, d=64, P=112, C=10; float32 mu[d], sd[d], W[(d+P)][C], b[C]."""
import json, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

# 4-neighborhood pairs for 8x8 grid (horizontal + vertical)
PAIRS = []
for r in range(8):
    for c in range(8):
        idx = r * 8 + c
        if c + 1 < 8:  # right neighbor
            PAIRS.append((idx, r * 8 + (c + 1)))
        if r + 1 < 8:  # down neighbor
            PAIRS.append((idx, (r + 1) * 8 + c))
# 56 horizontal + 56 vertical = 112 pairs

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 64
    P = len(PAIRS)  # 112
    D = d + P  # 176

    rng = np.random.default_rng(SEED)
    
    # Standardize original pixels per feature
    X = X_bytes.astype(np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    X_std = (X - mu) / sd
    
    # Pairwise products of standardized features
    X_pair = np.zeros((X.shape[0], P), dtype=np.float64)
    for p, (i, j) in enumerate(PAIRS):
        X_pair[:, p] = X_std[:, i] * X_std[:, j]
    
    # Combined features
    Z = np.concatenate([X_std, X_pair], axis=1).astype(np.float32)
    n, D_actual = Z.shape
    assert D_actual == D

    # Initialize weights (Xavier)
    W = (rng.uniform(-1, 1, (D, C)) * np.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, int(np.ceil(SAMPLES / n)))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            g = softmax_grad(scores, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    out = struct.pack("<4i", 0x4C50324C, d, P, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-localpoly: ./infer weights.bin in.rec N
 * Linear model on 64 pixels + 112 adjacent pairwise products (4-neighborhood). */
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

// Hardcoded 4-neighborhood pairs for 8x8 (row-major)
static const int PAIRS[112][2] = {
    // Horizontal pairs (56)
    {0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},
    {8,9},{9,10},{10,11},{11,12},{12,13},{13,14},{14,15},
    {16,17},{17,18},{18,19},{19,20},{20,21},{21,22},{22,23},
    {24,25},{25,26},{26,27},{27,28},{28,29},{29,30},{30,31},
    {32,33},{33,34},{34,35},{35,36},{36,37},{37,38},{38,39},
    {40,41},{41,42},{42,43},{43,44},{44,45},{45,46},{46,47},
    {48,49},{49,50},{50,51},{51,52},{52,53},{53,54},{54,55},
    {56,57},{57,58},{58,59},{59,60},{60,61},{61,62},{62,63},
    // Vertical pairs (56)
    {0,8},{8,16},{16,24},{24,32},{32,40},{40,48},{48,56},
    {1,9},{9,17},{17,25},{25,33},{33,41},{41,49},{49,57},
    {2,10},{10,18},{18,26},{26,34},{34,42},{42,50},{50,58},
    {3,11},{11,19},{19,27},{27,35},{35,43},{43,51},{51,59},
    {4,12},{12,20},{20,28},{28,36},{36,44},{44,52},{52,60},
    {5,13},{13,21},{21,29},{29,37},{37,45},{45,53},{53,61},
    {6,14},{14,22},{22,30},{30,38},{38,46},{46,54},{54,62},
    {7,15},{15,23},{23,31},{31,39},{39,47},{47,55},{55,63}
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4C50324C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d != 64 || P != 112 || C != 10) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int D = d + P; // 176
    
    long expected = 16L + 4L * (d + d + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *W = sd + d;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        // Standardize original pixels
        for (int j = 0; j < d; j++) {
            feat[j] = (xi[j] - mu[j]) / sd[j];
        }
        // Pairwise products
        for (int p = 0; p < P; p++) {
            int a = PAIRS[p][0];
            int b_idx = PAIRS[p][1];
            feat[d + p] = feat[a] * feat[b_idx];
        }
        // Linear scores
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < D; j++) {
                sum += feat[j] * W[(long)j * C + c];
            }
            scores[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```