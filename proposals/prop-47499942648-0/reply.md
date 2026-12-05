```hypothesis
label-rff: Random Fourier Features (RBF kernel approximation) with D=256 projection dimensions,
followed by logistic regression trained with Adam. The 8x8 optdigits pixels have local spatial
structure (strokes, loops) that linear models miss; RFF captures this non-linearity with a fixed
random projection (deterministic seed) and a small linear head. Expected dev accuracy > 0.965
(beating label-linear's 0.9613) at ~20k ops/item (still far below MLP/GBDT). Fails if accuracy
≤ 0.9613 or inference cost exceeds 2× label-linear.
```
```python
"""label-rff: Random Fourier Features (RBF kernel approx) + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Fixed random projection (seed 42), D=256, gamma=0.5 (RBF bandwidth). Adam lr=3e-3, L2=1e-4,
batch=64, epochs=min(100, ceil(600000/n)). Deterministic (seed 1 for training)."""
import json, math, struct, sys

import numpy as np

D = 256
GAMMA = 0.5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
RFF_SEED = 42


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

    # Z-score each pixel (ordinal)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Xz = (X.astype(np.float64) - mu) / sd

    # Fixed random projection for RFF: W_rand ~ N(0, gamma*I), b_rand ~ Uniform(0, 2π)
    rng_rff = np.random.default_rng(RFF_SEED)
    W_rand = (rng_rff.normal(0, 1, (D, d)) * math.sqrt(2.0 * GAMMA)).astype(np.float32)
    b_rand = (rng_rff.uniform(0, 2 * math.pi, D)).astype(np.float32)

    # Compute RFF features: phi = sqrt(2/D) * cos(W_rand @ x + b_rand)
    scale = math.sqrt(2.0 / D)
    Phi = np.cos(Xz.astype(np.float32) @ W_rand.T + b_rand) * scale  # (n, D)

    n, k = Phi.shape
    rng = np.random.default_rng(SEED)
    # Linear head on RFF features
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Phi[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights: magic, d, D, C, mu[d], sd[d], W_rand[D][d], b_rand[D], W[D][C], b[C]
    magic = 0x5246464C  # 'LFFR'
    out = struct.pack("<4i", magic, d, D, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_rand.astype("<f4").tobytes()
    out += b_rand.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff: Random Fourier Features + linear head. ./infer weights.bin in.rec N */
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
    float *hd = (float *)slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdi = (int32_t *)hd;
    if (hdi[0] != 0x5246464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdi[1], D = hdi[2], C = hdi[3];
    if (d != 64 || D != 256 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (d + d + (long)D * d + D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = hd + 4;
    const float *sd = mu + d;
    const float *W_rand = sd + d;
    const float *b_rand = W_rand + (long)D * d;
    const float *W = b_rand + D;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * D);
    float *score = malloc(sizeof(float) * C);
    float scale = sqrtf(2.0f / D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Compute RFF features: phi = scale * cos(W_rand @ z + b_rand), z = (x - mu) / sd */
        for (int u = 0; u < D; u++) {
            float acc = b_rand[u];
            const float *wrow = W_rand + (long)u * d;
            for (int j = 0; j < d; j++) {
                float z = (xi[j] - mu[j]) / sd[j];
                acc += wrow[j] * z;
            }
            phi[u] = scale * cosf(acc);
        }

        /* Linear head */
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int u = 0; u < D; u++) {
            float ph = phi[u];
            const float *wrow = W + (long)u * C;
            for (int c = 0; c < C; c++) score[c] += ph * wrow[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```