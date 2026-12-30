```hypothesis
Family: label-stat. Adds four global statistics (max, min, mean, std of per-position z-scores) to the positional linear features, capturing spike magnitude, level-shift direction, and dispersion changes from frequency anomalies. The model remains a linear classifier (fast inference) but with non-linear feature engineering tailored to the three anomaly types. Expects to beat label-linear on dev accuracy by >0.5% with negligible CPU overhead. If dev accuracy gain is <0.5%, the global features are insufficient for this task.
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    X = X_bytes.astype(np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd

    Z_max = Z.max(axis=1, keepdims=True)
    Z_min = Z.min(axis=1, keepdims=True)
    Z_mean = Z.mean(axis=1, keepdims=True)
    Z_std = Z.std(axis=1, keepdims=True)
    Z_std[Z_std == 0] = 1.0

    Z_aug = np.concatenate([Z, Z_max, Z_min, Z_mean, Z_std], axis=1).astype(np.float32)
    n, k = Z_aug.shape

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
            z, yy = Z_aug[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x53544154
    out = struct.pack("<4i", magic, d, 0, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W[:d].astype("<f4").tobytes()
    out += W[d:].astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || H != 0) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 16 + 4L * (2L*d + (long)d*C + 4L*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 4);
    float *mu = ptr; ptr += d;
    float *sd = ptr; ptr += d;
    float *W_pos = ptr; ptr += (long)d * C;
    float *W_global = ptr; ptr += 4L * C;
    float *bias = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float zmax = -1e30f, zmin = 1e30f, zsum = 0.0f;
        for (int j = 0; j < d; j++) {
            float val = (xi[j] - mu[j]) / sd[j];
            z[j] = val;
            zsum += val;
            if (val > zmax) zmax = val;
            if (val < zmin) zmin = val;
        }
        float zmean = zsum / d;
        float zvar = 0.0f;
        for (int j = 0; j < d; j++) {
            float diff = z[j] - zmean;
            zvar += diff * diff;
        }
        float zstd = sqrtf(zvar / d);
        if (zstd == 0.0f) zstd = 1.0f;

        float global[4] = {zmax, zmin, zmean, zstd};

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            for (int c = 0; c < C; c++) scores[c] += zj * W_pos[(long)j * C + c];
        }
        for (int g = 0; g < 4; g++) {
            float gg = global[g];
            for (int c = 0; c < C; c++) scores[c] += gg * W_global[(long)g * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```