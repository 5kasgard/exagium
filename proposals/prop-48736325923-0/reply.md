```hypothesis
Family: label-poly2 (degree-2 polynomial features on adjacent pixels for grid-structured ordinal data).
Why: Optdigits 8×8 digits have strong local spatial structure (strokes, loops) that a linear model misses; adding only the 112 horizontal/vertical adjacent pairwise products to the 64 z-scored pixels yields 176 features—still tiny, convex training, fast inference. Beats label-linear (0.9613) by capturing local interactions without the cost of a full MLP or GBDT.
Failure signal: Dev accuracy ≤ 0.9613 or inference cost > 2× label-linear (~10k Ir/item) means the adjacent interactions don't add enough discriminative power.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

ADJ_PAIRS = []
for r in range(8):
    for c in range(7):
        ADJ_PAIRS.append((r * 8 + c, r * 8 + c + 1))
for r in range(7):
    for c in range(8):
        ADJ_PAIRS.append((r * 8 + c, (r + 1) * 8 + c))
N_PAIRS = len(ADJ_PAIRS)  # 112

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
    assert d == 64, "Expected 64 pixels for optdigits"

    rng = np.random.default_rng(SEED)

    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    Z = (X - mu) / sd  # (n, 64) float64

    n = X.shape[0]
    nfeat = d + N_PAIRS  # 176
    F = np.zeros((n, nfeat), dtype=np.float32)
    F[:, :d] = Z.astype(np.float32)
    for idx, (i, j) in enumerate(ADJ_PAIRS):
        F[:, d + idx] = Z[:, i] * Z[:, j]

    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            f, yy = F[idx], y[idx]

            scores = f @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_scores = (probs / len(yy)).astype(np.float32)

            grad_W = f.T @ grad_scores + L2 * W
            grad_b = grad_scores.sum(axis=0)
            grads = [grad_W, grad_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x504F4C59  # "POLY"
    out = struct.pack("<4i", magic, d, nfeat, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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

static const int adj_pairs[112][2] = {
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x504F4C59) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nfeat = hd[2], C = hd[3];
    if (d != 64 || nfeat != 176 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * d * 2 + 4L * nfeat * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *W = sd + d;
    const float *b = W + (long)nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            feat[j] = (xi[j] - mu[j]) / sd[j];
        }
        for (int p = 0; p < 112; p++) {
            int i1 = adj_pairs[p][0];
            int i2 = adj_pairs[p][1];
            feat[d + p] = feat[i1] * feat[i2];
        }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < nfeat; f++) {
            float fv = feat[f];
            const float *w = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += fv * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```