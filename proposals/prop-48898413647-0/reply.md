```hypothesis
Family: label-poly2adj (degree-2 polynomial with spatially adjacent pixel interactions).
Why: Optdigits 8x8 digits have strong local spatial correlations (strokes, curves); quadratic terms on 4-neighbor pairs (112 pairs) capture junctions and curvature that linear models miss, while adding only ~112 features.
Failure condition: Dev accuracy ≤ 0.9613 (label-linear baseline), showing adjacent interactions don't help beyond linear.
```
```python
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
    d = card["input"]["bytes"]
    assert d == 64

    # 4-neighbor adjacency pairs for 8x8 grid
    pairs = []
    for r in range(8):
        for c in range(8):
            idx = r * 8 + c
            if c < 7:
                pairs.append((idx, idx + 1))
            if r < 7:
                pairs.append((idx, idx + 8))
    P = len(pairs)  # 112

    rng = np.random.default_rng(SEED)

    # Z-score encoding per pixel
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd)

    # Quadratic features for adjacent pairs
    n = X.shape[0]
    Z_quad = np.empty((n, P), dtype=np.float32)
    for p, (j, k) in enumerate(pairs):
        Z_quad[:, p] = Z[:, j] * Z[:, k]
    F = np.concatenate([Z, Z_quad], axis=1)
    k_feat = F.shape[1]  # 176

    # Softmax with Adam
    W = (rng.uniform(-1, 1, (k_feat, C)) * math.sqrt(6.0 / k_feat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(F_batch, y_batch):
        S = F_batch @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(y_batch)), y_batch] -= 1.0
        return (P / len(y_batch)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Fb, yb = F[idx], y[idx]
            g = softmax_grad(Fb, yb)
            grads = [Fb.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export: magic, d, P, C, mu[64], sd[64], Wlin[64*10], Wquad[112*10], b[10]
    magic = 0x504F4C32  # 'POL2'
    out = struct.pack("<4i", magic, d, P, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W[:64].astype("<f4").tobytes()
    out += W[64:].astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d != 64 || P != 112 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (2 * d + 64 * C + P * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *Wlin = sd + d;
    const float *Wquad = Wlin + 64 * C;
    const float *bias = Wquad + P * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64], scores[10];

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
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) / sd[j];
        }

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        for (int j = 0; j < d; j++) {
            float zj = z[j];
            const float *w = Wlin + j * C;
            for (int c = 0; c < C; c++) scores[c] += zj * w[c];
        }

        for (int p = 0; p < P; p++) {
            int j = pairs[p][0], k = pairs[p][1];
            float prod = z[j] * z[k];
            const float *w = Wquad + p * C;
            for (int c = 0; c < C; c++) scores[c] += prod * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```