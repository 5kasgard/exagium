```hypothesis
Family: label-rff — Random Fourier Features + closed-form ridge regression (Rahimi & Recht 2007).
Each pixel contributes a linear term to a pre-activation that is cos()'d, giving H random cosine
features; class scores are a fixed linear readout solved exactly by ridge (no SGD, fully
deterministic). Unlike the existing MLPs (gradient-trained) and GBDT (sequential trees), this is a
kernel-method family: with H=600 features on z-scored 8x8 digits it should sit near the RFF
convergence of an RBF kernel (~0.98 on optdigits), competitive with label-gbdt, while inference is
one table-lookup accumulation plus H cos() and H*C MACs — similar cost to label-mlp16 (~9k Ir/item),
roughly 5x cheaper than label-gbdt. Failure signal: dev accuracy <= 0.97 (clearly below GBDT's
0.9791) would show the kernel approximation is too coarse for this feature space.
```
```python
"""label-rff: Random Fourier Features + ridge regression for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Ordinal bytes are z-scored; H random cosine features phi_h(x) = cos(w_h . z + b_h) with w ~ N(0, I/sqrt(2)),
b ~ U(0, 2*pi); class weights are the exact ridge solution (Phi' Phi + lam I) beta = Phi' Y with a bias
feature. Weights file: int32 magic 0x52464631, d, H, C; float32 T[d][256][H] (per-byte contributions),
b1[H]; float32 W2[H][C], b2[C]. Inference: acc = sum_j T[j][x_j] + b1; h = cos(acc); argmax(W2' h + b2)."""
import json, struct, sys

import numpy as np

H, LAM, SEED = 600, 1e-3, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0.0] = 1.0
    Z = (X.astype(np.float64) - mu) / sd
    W1 = rng.standard_normal((d, H)) / np.sqrt(2.0)
    b1 = rng.uniform(0.0, 2.0 * np.pi, H)
    Phi = np.cos(Z @ W1 + b1)
    Phi = np.concatenate([Phi, np.ones((n, 1))], axis=1)
    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    A = Phi.T @ Phi + LAM * np.eye(H + 1)
    B = Phi.T @ Y
    beta = np.linalg.solve(A, B)
    W2 = beta[:H]
    b2 = beta[H]
    T = np.empty((d, 256, H), np.float32)
    for j in range(d):
        v = np.arange(256, dtype=np.float64)
        T[j] = ((W1[j] * (v[:, None] - mu[j])) / sd[j]).astype(np.float32)
    out = (struct.pack("<4i", 0x52464631, d, H, C)
           + np.ascontiguousarray(T).astype("<f4").tobytes()
           + b1.astype("<f4").tobytes()
           + np.ascontiguousarray(W2).astype("<f4").tobytes()
           + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff: random Fourier features + ridge readout. ./infer weights.bin in.rec N
 * Record: 4-byte LE length then bytes. Output record: one byte, argmax class (first max wins).
 * Weights: int32 magic 0x52464631, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd0, d, H, C;
    memcpy(&hd0, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (hd0 != 0x52464631 || d < 1 || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(wb + 16), *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * (size_t)H);
    float *s = malloc(sizeof(float) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int h = 0; h < H; h++) acc[h] = cosf(acc[h]);
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float a = acc[h];
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) s[c] += a * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```