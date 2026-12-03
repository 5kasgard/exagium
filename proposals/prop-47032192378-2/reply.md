```hypothesis
Family: label-fm (Factorization Machine). Learns a linear weight and K-dim embedding per (feature, value) pair, capturing all pairwise feature interactions via dot products. The Adult task has 14 mixed ordinal/categorical features where interactions (e.g., education × occupation) are known to matter; FM models this with O(d²K) inference (d=14, K=8 → ~728 mults/item), far cheaper than MLP/GBDT. If dev accuracy ≤ 0.8524 (label-linear), the hypothesis fails.
```
```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.float32(0.0)

    mw, mV, mb = np.zeros_like(w), np.zeros_like(V), np.float32(0.0)
    vw, vV, vb = np.zeros_like(w), np.zeros_like(V), np.float32(0.0)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            scores = np.full(bsz, bias, dtype=np.float32)
            for f in range(d):
                scores += w[f, xb[:, f]]
            for f in range(d):
                for g in range(f + 1, d):
                    Vf = V[f, xb[:, f]]
                    Vg = V[g, xb[:, g]]
                    scores += np.sum(Vf * Vg, axis=1)

            sig = 1.0 / (1.0 + np.exp(-scores))
            dz = (sig - yb).astype(np.float32)

            db = np.sum(dz)
            dw = np.zeros_like(w)
            dV = np.zeros_like(V)

            for f in range(d):
                np.add.at(dw[f], xb[:, f], dz)

            for f in range(d):
                for g in range(f + 1, d):
                    Vf = V[f, xb[:, f]]
                    Vg = V[g, xb[:, g]]
                    dz_exp = dz[:, None]
                    np.add.at(dV[f], xb[:, f], dz_exp * Vg)
                    np.add.at(dV[g], xb[:, g], dz_exp * Vf)

            dw += L2 * w
            dV += L2 * V
            db += L2 * bias

            t += 1
            mw = 0.9 * mw + 0.1 * dw
            vw = 0.999 * vw + 0.001 * dw * dw
            w -= LR * (mw / (1 - 0.9**t)) / (np.sqrt(vw / (1 - 0.999**t)) + 1e-8)

            mV = 0.9 * mV + 0.1 * dV
            vV = 0.999 * vV + 0.001 * dV * dV
            V -= LR * (mV / (1 - 0.9**t)) / (np.sqrt(vV / (1 - 0.999**t)) + 1e-8)

            mb = 0.9 * mb + 0.1 * db
            vb = 0.999 * vb + 0.001 * db * db
            bias -= LR * (mb / (1 - 0.9**t)) / (np.sqrt(vb / (1 - 0.999**t)) + 1e-8)

    out = struct.pack("<4i f", 0x464D3130, d, K, C, bias)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hdi = (int32_t *)wb;
    float *hdf = (float *)(wb + 16);
    if (hdi[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdi[1], K = hdi[2], C = hdi[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    float bias = hdf[0];
    float *w = hdf + 1;
    float *V = w + (long)d * 256;

    long expected = 20 + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias;
        for (int f = 0; f < d; f++) score += w[f * 256 + xi[f]];
        for (int f = 0; f < d; f++) {
            const float *Vf = V + (long)f * 256 * K + (long)xi[f] * K;
            for (int g = f + 1; g < d; g++) {
                const float *Vg = V + (long)g * 256 * K + (long)xi[g] * K;
                for (int kk = 0; kk < K; kk++) score += Vf[kk] * Vg[kk];
            }
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```