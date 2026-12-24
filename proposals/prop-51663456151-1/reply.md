```hypothesis
Family: label-resfeat — a small, physics-motivated feature set + balanced logistic regression (IRLS).
The three anomaly types are exactly what simple window features expose: an injected spike is a large
one-step residual after neighbour smoothing; a level shift is the difference of half-window means; a
frequency change raises the mean absolute second difference (local jitter). Raw byte values plus first
differences complete the set (131 features). IRLS on standardized features with class balancing is
deterministic, trains in seconds on 4000 rows, and should beat label-linear, whose per-byte tables
cannot express these cross-sample statistics. If dev accuracy is not above label-linear's (or does not
match it at far lower per-item cost), the residual features do not separate the anomalies and the
family fails.
```

```python
"""label-resfeat: residual/shift/jitter window features + balanced logistic regression (IRLS).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, numpy only)
Weights format: int32 magic 0x414C524D, F, C, 0; then float64 mean[F], sd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x414C524D
FEATS = 64 + 63 + 4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(v, axis=1)
    half = v[:, 32:].mean(axis=1) - v[:, :32].mean(axis=1)
    spike = np.abs(v[:, 1:-1] - 0.5 * (v[:, :-2] + v[:, 2:])).max(axis=1)
    d2 = v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]
    md2 = np.abs(d2).max(axis=1)
    jit = np.abs(d2).mean(axis=1)
    return np.concatenate([v, d1, half[:, None], spike[:, None], md2[:, None], jit[:, None]], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    C = card["classes"]
    n = X.shape[0]
    Fraw = features(X)
    mu = Fraw.mean(axis=0)
    sd = Fraw.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = (Fraw - mu) / sd
    Zd = np.concatenate([Z, np.ones((n, 1))], axis=1)
    beta = np.zeros(FEATS + 1)
    # balanced class weights
    cnt = np.bincount(y.astype(np.int64), minlength=C).astype(np.float64)
    w = np.where(cnt > 0, n / (C * np.maximum(cnt, 1.0)), 1.0)[y.astype(np.int64)]
    LAM, LAM0 = 1.0, 1e-6
    for _ in range(20):
        s = Zd @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(s, -30.0, 30.0)))
        r = w * p * (1.0 - p)
        Hs = Zd.T * r
        H = Hs @ Zd
        g = Zd.T @ (w * (p - y))
        H[np.arange(FEATS), np.arange(FEATS)] += LAM
        H[FEATS, FEATS] += LAM0
        g[:FEATS] += LAM * beta[:FEATS]
        step = np.linalg.solve(H + 1e-9 * np.eye(FEATS + 1), g)
        beta -= step
    W = beta[:FEATS]
    b = beta[FEATS:]
    out = struct.pack("<4i", MAGIC, FEATS, C, 0)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += np.tile(W, (C, 1)).astype("<f8").tobytes()  # row 0 unused; kept for a rectangular layout
    # overwrite: W[1] is the log-odds row, W[0] zeros (2-class argmax via score comparison)
    Wmat = np.zeros((C, FEATS))
    if C == 2:
        Wmat[1] = W
    else:
        for c in range(C):
            Wmat[c] = 0.0
        Wmat[y.astype(np.int64).max() % C] = W  # degenerate fallback; task is binary
    out = struct.pack("<4i", MAGIC, FEATS, C, 0)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += Wmat.astype("<f8").tobytes()
    bvec = np.zeros(C)
    if C == 2:
        bvec[1] = b
    out += bvec.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat: ./infer weights.bin in.rec N
 * Features (must match train.py: byte b -> v = b*8/255 - 4):
 *   64 raw values, 63 first differences, half-mean shift, max interior spike residual,
 *   max |second difference|, mean |second difference|.  z-scored, then class-1 log-odds.
 * Weights: int32 magic 0x414C524D, F, C, 0; float64 mean[F], sd[F], W[C][F], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FEATS 131
#define MAGIC 0x414C524D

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

static double v_[64], d1[63], d2[62], feats[FEATS];

static void compute_features(const unsigned char *xb) {
    for (int j = 0; j < 64; j++) v_[j] = (double)xb[j] * (8.0 / 255.0) - 4.0;
    for (int j = 0; j < 63; j++) d1[j] = v_[j + 1] - v_[j];
    for (int j = 0; j < 62; j++) d2[j] = v_[j + 2] - 2.0 * v_[j + 1] + v_[j];
    for (int j = 0; j < 64; j++) feats[j] = v_[j];
    for (int j = 0; j < 63; j++) feats[64 + j] = d1[j];
    double h0 = 0.0, h1 = 0.0;
    for (int j = 0; j < 32; j++) { h0 += v_[j]; h1 += v_[32 + j]; }
    feats[127] = h1 / 32.0 - h0 / 32.0;
    double spike = 0.0;
    for (int j = 1; j < 63; j++) {
        double r = v_[j] - 0.5 * (v_[j - 1] + v_[j + 1]);
        if (r < 0) r = -r;
        if (r > spike) spike = r;
    }
    feats[128] = spike;
    double md2 = 0.0, jit = 0.0;
    for (int j = 0; j < 62; j++) {
        double a = d2[j] < 0 ? -d2[j] : d2[j];
        if (a > md2) md2 = a;
        jit += a;
    }
    feats[129] = md2;
    feats[130] = jit / 62.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C, zero;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&zero, wb + 12, 4);
    if (magic != MAGIC || F != FEATS || C < 2 || C > 256 || zero != 0 ||
        nw != 16L + 8L * (2L * F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + F;
    const double *W = sd + F;
    const double *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            const double *wc = W + (long)c * FEATS;
            for (int j = 0; j < FEATS; j++) s += wc[j] * ((feats[j] - mu[j]) / sd[j]);
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(wb); free(x);
    return 0;
}
```