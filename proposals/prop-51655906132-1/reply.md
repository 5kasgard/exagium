```hypothesis
Family: label-featlin — temporal feature logistic regression. Decode each byte window to sample values v = x/255*8-4, and build features [v, first difference, second difference] (192 features). A linear model on these features captures the three injected anomaly types directly: spikes appear as huge |second differences|, level shifts as a sustained one-sided first-difference run, frequency changes as anomalous local difference patterns — structure the per-byte lookup-table model (label-linear) cannot represent because it ignores time order. Train a deterministic weighted logistic regression (full-batch Adam, fixed seed) on all of train.in. Export weights as float32 vectors so infer.c is one 192-dot-product per item (~2k instructions), far cheaper than label-linear's 64x256 table walk. If dev accuracy is <= label-linear's, the hypothesis is refuted (temporal differencing does not help).
```
```python
"""label-featlin: logistic regression over temporal features (value, d1, d2) for the
anomaly task. Deterministic: fixed seed, full-batch Adam, numpy only.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights format: int32 magic 0x464C5431, d, F, C; float32 W[F*C], b[C].
score_c = b[c] + sum_f feat[f] * W[f*C+c]."""
import json, struct, sys

import numpy as np

SEED, EPOCHS, LR, L2, POS_W = 1, 600, 0.08, 1e-3, 3.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0          # decode to sample values
    d1 = np.zeros_like(v); d1[:, 1:] = v[:, 1:] - v[:, :-1]
    d2 = np.zeros_like(v); d2[:, 2:] = v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2]
    return np.concatenate([v, d1, d2], axis=1)            # (n, 3d)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n = F.shape[0]
    w = np.where(y == 1, POS_W, 1.0) / n

    rng = np.random.default_rng(SEED)
    W = np.zeros((F.shape[1], C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    for t in range(1, EPOCHS + 1):
        s = F @ W + b
        s -= s.max(axis=1, keepdims=True)
        P = np.exp(s); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) * w[:, None]
        gW = F.T @ G + L2 * W
        gb = G.sum(axis=0)
        for p, g, m, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            vv *= 0.999; vv += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x464C5431, d, F.shape[1], C)
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featlin: ./infer weights.bin in.rec N
 * Features: v = byte/255*8-4, d1, d2 (3d features). Linear scores, argmax (first wins).
 * Weights: int32 magic 0x464C5431, d, F, C; float32 W[F*C], b[C]. Output: one byte per record. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464C5431) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 1 || d > 65536 || C < 1 || C > 256 || F != 3 * d ||
        nw != 16 + 4L * ((long)F * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4), *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * d);
    double *d1 = malloc(sizeof(double) * d);
    double *d2 = malloc(sizeof(double) * d);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) v[j] = xi[j] / 255.0 * 8.0 - 4.0;
        for (int j = 0; j < d; j++) {
            d1[j] = j ? v[j] - v[j - 1] : 0.0;
            d2[j] = j > 1 ? v[j] - 2.0 * v[j - 1] + v[j - 2] : 0.0;
        }
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *w0 = W + (long)j * C, *w1 = W + (long)(d + j) * C, *w2 = W + (long)(2 * d + j) * C;
            for (int c = 0; c < C; c++) s[c] += v[j] * w0[c] + d1[j] * w1[c] + d2[j] * w2[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```