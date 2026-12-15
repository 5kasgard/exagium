```hypothesis
Family: label-rff (Random Fourier Features + linear classifier). Approximates an RBF kernel on the 64
z-scored pixels using D=256 random Fourier features (cos(Wx+b)), then trains a logistic regression
on top with the same Adam recipe as label-linear. The RBF kernel is known to work well on
optdigits (~98%+); RFF brings that non-linearity with only one extra matrix multiply and cos at
inference. If dev accuracy ≤ 0.9613 (label-linear), the kernel approximation isn't helping here.
```
```python
"""label-rff: Random Fourier Features (RBF kernel approx) + linear head for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exports: magic 0x52464631, d, D, C; float32 mean[d], std[d], W_rff[D*d], b_rff[D], W_out[D*C], b_out[C]."""
import json, math, struct, sys

import numpy as np

D = 256          # number of random Fourier features
GAMMA = 0.05     # RBF kernel bandwidth parameter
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

    rng = np.random.default_rng(SEED)

    # z-score each pixel (ordinal)
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float64) - mu) / sd

    # Random Fourier Features: W ~ N(0, gamma*I), b ~ U(0, 2π)
    W_rff = (rng.normal(0.0, math.sqrt(GAMMA), (D, d))).astype(np.float32)
    b_rff = (rng.uniform(0.0, 2.0 * math.pi, D)).astype(np.float32)

    # Compute features for all training data: Z = cos(Xn @ W_rff.T + b_rff) * sqrt(2/D)
    Z = np.cos(Xn.astype(np.float32) @ W_rff.T + b_rff) * math.sqrt(2.0 / D)

    n, k = Z.shape  # k == D
    # Linear head: W_out [D, C], b_out [C]
    W_out = np.zeros((k, C), np.float32)
    b_out = np.zeros(C, np.float32)
    params = [W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W_out + b_out
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            # gradients with L2 on W_out only
            grads = [z.T @ g + L2 * W_out, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", 0x52464631, d, D, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_rff.astype("<f4").tobytes()
    out += b_rff.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class (argmax). */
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
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 16L + 4L * (2L * d + (long)D * d + D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W_rff = std + d;
    const float *b_rff = W_rff + (long)D * d;
    const float *W_out = b_rff + D;
    const float *b_out = W_out + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *z  = malloc(sizeof(float) * D);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* normalize */
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];
        /* RFF: z = cos(W_rff * xn + b_rff) * sqrt(2/D) */
        const float scale = sqrtf(2.0f / D);
        for (int u = 0; u < D; u++) {
            float sum = b_rff[u];
            const float *w = W_rff + (long)u * d;
            for (int j = 0; j < d; j++) sum += w[j] * xn[j];
            z[u] = cosf(sum) * scale;
        }
        /* linear head */
        for (int c = 0; c < C; c++) sc[c] = b_out[c];
        for (int u = 0; u < D; u++) {
            float zu = z[u];
            const float *w = W_out + (long)u * C;
            for (int c = 0; c < C; c++) sc[c] += zu * w[c];
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```