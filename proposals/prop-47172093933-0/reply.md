```hypothesis
Family: label-rff (Random Fourier Features for RBF kernel approximation).
Why: Optdigits benefits from RBF kernel (non-linear pixel interactions); RFF gives an explicit
feature map enabling fast linear inference. With D=512 features, expect ~0.975 accuracy at
~20k Ir/item, beating label-linear (0.961) and approaching label-mlp16 (0.977) with simpler code.
Failure: If dev accuracy ≤ 0.965 or Ir/item > 50k, the feature count or bandwidth is wrong.
```
```python
"""label-rff: Random Fourier Features approximating RBF kernel + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic(0x52464631) int32, d int32, D int32, C int32, gamma float32
  mean[d] float32, std[d] float32
  W[D*d] float32, b[D] float32
  Wlin[D*C] float32, blin[C] float32"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen a priori for 8x8 digits, z-scored)
D = 512          # number of random Fourier features
GAMMA = 1.0      # RBF bandwidth parameter (after z-scoring)
SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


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

    # Z-score each pixel (ordinal encoding per card)
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xz = (Xf - mean) / std

    # Sample random Fourier features: W ~ N(0, gamma*I), b ~ Uniform(0, 2π)
    W_rff = (rng.normal(0, math.sqrt(GAMMA), (D, d))).astype(np.float32)
    b_rff = (rng.uniform(0, 2 * math.pi, D)).astype(np.float32)

    # Compute RFF features for all training data: sqrt(2/D) * cos(Xz @ W_rff.T + b_rff)
    scale = math.sqrt(2.0 / D)
    Z = np.cos(Xz.astype(np.float32) @ W_rff.T + b_rff) * scale  # (n, D)

    n, k = Z.shape  # k == D
    # Linear classifier on RFF features
    W_lin = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_lin, b_lin]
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
            g = softmax_grad(z @ W_lin + b_lin, yy)
            grads = [z.T @ g + L2 * W_lin, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    out = struct.pack("<4if", 0x52464631, d, D, C, GAMMA)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_rff.astype("<f4").tobytes()
    out += b_rff.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0..9).
 * Weights format (see train.py): magic, d, D, C, gamma, mean[d], std[d], W[D*d], b[D], Wlin[D*C], blin[C] */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x52464631) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], D = hdr[2], C = hdr[3];
    float gamma = *(float *)(hdr + 4);
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad dims\n"); return 3; }

    float *mean = (float *)(hdr + 5);
    float *std  = mean + d;
    float *Wrff = std + d;
    float *brff = Wrff + (long)D * d;
    float *Wlin = brff + D;
    float *blin = Wlin + (long)D * C;

    long expected = 20 + 4L * (2L*d + (long)D*d + D + (long)D*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);
    float scale = sqrtf(2.0f / D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score and compute RFF features: z = scale * cos(Wrff * x_z + brff)
        for (int u = 0; u < D; u++) {
            float sum = brff[u];
            const float *w = Wrff + (long)u * d;
            for (int j = 0; j < d; j++) {
                float xz = (xi[j] - mean[j]) / std[j];
                sum += w[j] * xz;
            }
            z[u] = scale * cosf(sum);
        }

        // Linear classification
        for (int c = 0; c < C; c++) scores[c] = blin[c];
        for (int u = 0; u < D; u++) {
            float zu = z[u];
            const float *w = Wlin + (long)u * C;
            for (int c = 0; c < C; c++) scores[c] += zu * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```