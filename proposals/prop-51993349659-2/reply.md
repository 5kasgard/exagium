```hypothesis
Family: handresid-log — hand-crafted temporal residual features + linear logistic head.
Decode each byte window to floats, subtract a centered moving-average baseline (window 5), and use as features
the full residual vector R[64], first differences D[63] and second differences DD[62] (189 features, standardized
with training stats). Spikes give huge |R|, level shifts give sustained R plus one big D, frequency changes give
large |DD| — so a linear model on these features should separate the three injected anomaly types with far fewer
instructions than the 8789 of anomfeat or 493588 of feat-mlp, targeting >= 0.97 dev accuracy at ~2-3k instr/item.
Risk: if sinusoid phase/noise makes residuals no more informative than raw bytes, dev accuracy will sit at the
0.96 label-linear level instead of beating 0.9595, which would falsify the hypothesis.
```
```python
"""handresid-log: logistic regression on moving-average residual, diff and second-diff features.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (all computed identically in infer.c): v = byte*8/255 - 4; baseline = centered moving mean of 5
(edge-padded); R = v - baseline (64), D = diff(v) (63), DD = second diff (62); standardized.
Weights file: int32 magic 0x52484C31, int32 F=189, float32 mu[F], sd[F], w[F], b."""
import json, struct, sys

import numpy as np

D_BYTES = 64
SEED, LR, L2, EPOCHS, BATCH = 1, 0.05, 1e-4, 400, 128
F = 64 + 63 + 62


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = v.shape
    pad = np.pad(v, ((0, 0), (2, 2)), mode="edge")
    base = (pad[:, 0:d] + pad[:, 1:d + 1] + pad[:, 2:d + 2] + pad[:, 3:d + 3] + pad[:, 4:d + 4]) / 5.0
    R = v - base
    D = np.diff(v, axis=1)
    DD = np.diff(v, 2, axis=1)
    return np.concatenate([R, D, DD], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D_BYTES)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Z = features(X)
    mu, sd = Z.mean(0), Z.std(0)
    sd[sd < 1e-9] = 1.0
    Zs = (Z - mu) / sd
    n = Zs.shape[0]
    rng = np.random.default_rng(SEED)
    w = np.zeros(F, np.float64)
    b = 0.0
    m = np.zeros(F); vv = np.zeros(F); mb = 0.0; vb = 0.0
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zb, yb = Zs[idx], y[idx]
            p = 1.0 / (1.0 + np.exp(-(zb @ w + b)))
            g = (p - yb) / len(yb)
            gw = zb.T @ g + L2 * w
            gb = g.sum()
            t += 1
            m = 0.9 * m + 0.1 * gw; vv = 0.999 * vv + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<ii", 0x52484C31, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* handresid-log: ./infer weights.bin in.rec N
 * Reads int32 magic 0x52484C31, int32 F (=189), float32 mu[F], sd[F], w[F], float32 b.
 * Per record of 64 bytes: v = byte*8/255 - 4; centered moving mean of 5 (edge padded);
 * R[64] = v - base, D[63], DD[62]; standardize; p = sigmoid(dot); output byte 1 if p > 0.5 else 0. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define FR 189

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    long expect = 8 + 4L * FR * 3 + 4;
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, f;
    memcpy(&magic, wb, 4); memcpy(&f, wb + 4, 4);
    if (magic != 0x52484C31 || f != FR) { fprintf(stderr, "bad weights header\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + FR, *w = sd + FR;
    float b; memcpy(&b, wb + 8 + 4L * FR * 3, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float v[D], base[D], z[FR];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int j = 0; j < D; j++) v[j] = xi[j] * (8.0f / 255.0f) - 4.0f;
        for (int j = 0; j < D; j++) {
            float s = 0;
            for (int o = -2; o <= 2; o++) {
                int jj = j + o; if (jj < 0) jj = 0; if (jj > D - 1) jj = D - 1;
                s += v[jj];
            }
            base[j] = s / 5.0f;
        }
        int c = 0;
        for (int j = 0; j < D; j++) z[c++] = v[j] - base[j];
        for (int j = 0; j < D - 1; j++) z[c++] = v[j + 1] - v[j];
        for (int j = 0; j < D - 2; j++) z[c++] = v[j + 2] - 2.0f * v[j + 1] + v[j];
        float s = b;
        for (int j = 0; j < FR; j++) s += w[j] * ((z[j] - mu[j]) / sd[j]);
        float p = 1.0f / (1.0f + expf(-s));
        unsigned char out = p > 0.5f ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout); fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```