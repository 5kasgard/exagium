```hypothesis
spec-log: time-domain statistics plus DFT-bin magnitudes 1..32 fed to L2 logistic regression.
Spikes inject broadband energy, level shifts move the mean/DC, and frequency changes move the
spectral peak, so these features directly target the three anomaly types. Fails if dev accuracy
does not clearly exceed label-linear (~0.96) or if per-item cost is not far below an MLP.
```

```python
import json, math, struct, sys

import numpy as np

BINS = list(range(1, 33))
D_TIME = 6
D = D_TIME + len(BINS)
MAGIC = 0x53504543


def read_records(path):
    data = open(path, "rb").read()
    recs = []
    i = 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        recs.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return recs


def features(X):
    V = X.astype(np.float64)
    n = V.shape[0]
    mean = V.mean(axis=1, keepdims=True)
    std = V.std(axis=1, keepdims=True)
    mx = V.max(axis=1, keepdims=True)
    mn = V.min(axis=1, keepdims=True)
    centered = V - mean
    s = np.sign(centered)
    zc = ((s[:, :-1] * s[:, 1:]) < 0).sum(axis=1, keepdims=True) / 63.0
    t = np.arange(64, dtype=np.float64)
    re = np.zeros((n, len(BINS)), dtype=np.float64)
    im = np.zeros((n, len(BINS)), dtype=np.float64)
    for bi, k in enumerate(BINS):
        phase = 2.0 * math.pi * k * t / 64.0
        re[:, bi] = (V * np.cos(phase)[None, :]).sum(axis=1)
        im[:, bi] = -(V * np.sin(phase)[None, :]).sum(axis=1)
    mag = np.sqrt(re * re + im * im) / 64.0
    return np.concatenate([mean, std, mx, mn, mx - mn, zc, mag], axis=1)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def fit_logreg(F, y, alpha, lr, n_iter):
    n, d = F.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    for _ in range(n_iter):
        z = F @ w + b
        p = sigmoid(z)
        diff = p - y
        gw = (F.T @ diff) / n + alpha * w
        gb = diff.mean()
        w -= lr * gw
        b -= lr * gb
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    n_all = X.shape[0]
    n_tune = max(1, int(round(0.2 * n_all)))
    n_tr = n_all - n_tune
    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_tu, y_tu = X[n_tr:], y[n_tr:]

    F_tr = features(X_tr)
    F_tu = features(X_tu)
    mu = F_tr.mean(axis=0)
    sig = F_tr.std(axis=0)
    sig[sig == 0.0] = 1.0
    Fn_tr = (F_tr - mu) / sig
    Fn_tu = (F_tu - mu) / sig

    best = None
    best_acc = -1.0
    for alpha in (1e-5, 1e-4, 1e-3, 1e-2):
        for lr in (0.5, 0.1, 0.05, 0.01):
            for it in (2000, 5000):
                w, b = fit_logreg(Fn_tr, y_tr, alpha, lr, it)
                z = Fn_tu @ w + b
                pred = (z > 0.0).astype(np.int64)
                acc = float((pred == y_tu).mean())
                if acc > best_acc:
                    best_acc = acc
                    best = (alpha, lr, it)

    alpha, lr, it = best
    F_all = features(X)
    mu = F_all.mean(axis=0)
    sig = F_all.std(axis=0)
    sig[sig == 0.0] = 1.0
    Fn_all = (F_all - mu) / sig
    w, b = fit_logreg(Fn_all, y, alpha, lr, it)

    F_tu_all = features(X_tu)
    Fn_tu_all = (F_tu_all - mu) / sig
    z_tu = Fn_tu_all @ w + b
    best_thr = 0.0
    best_t_acc = -1.0
    thr = -3.0
    while thr <= 3.0001:
        pred = (z_tu > thr).astype(np.int64)
        acc = float((pred == y_tu).mean())
        if acc > best_t_acc:
            best_t_acc = acc
            best_thr = thr
        thr += 0.05

    out = bytearray()
    out += struct.pack("<2i", MAGIC, D)
    out += mu.astype("<f4").tobytes()
    out += sig.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<2f", b, best_thr)
    open(sys.argv[4], "wb").write(bytes(out))


if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MAGIC 0x53504543u
#define D 38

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
    uint32_t k = (uint32_t)buf[*pos] | ((uint32_t)buf[*pos + 1] << 8) |
                 ((uint32_t)buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + (long)k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {(unsigned char)(k & 255), (unsigned char)((k >> 8) & 255),
                          (unsigned char)((k >> 16) & 255), (unsigned char)((k >> 24) & 255)};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = (uint32_t)wb[0] | ((uint32_t)wb[1] << 8) |
                     ((uint32_t)wb[2] << 16) | ((uint32_t)wb[3] << 24);
    uint32_t d = (uint32_t)wb[4] | ((uint32_t)wb[5] << 8) |
                 ((uint32_t)wb[6] << 16) | ((uint32_t)wb[7] << 24);
    if (magic != MAGIC || d != D) { fprintf(stderr, "bad weights\n"); return 3; }
    long expect = 16L + 12L * (long)d;
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *f32 = (const float *)(wb + 8);
    const float *mu = f32;
    const float *sig = mu + d;
    const float *w = sig + d;
    float bias = w[d];
    float thr = w[d + 1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * (size_t)d);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double v[64];
        double sum = 0.0;
        for (int j = 0; j < 64; j++) { v[j] = (double)xi[j]; sum += v[j]; }
        double mean = sum / 64.0;
        double var = 0.0;
        for (int j = 0; j < 64; j++) { double t = v[j] - mean; var += t * t; }
        double std = sqrt(var / 64.0);
        double mx = v[0], mn = v[0];
        for (int j = 1; j < 64; j++) { if (v[j] > mx) mx = v[j]; if (v[j] < mn) mn = v[j]; }
        double zc = 0.0;
        for (int j = 0; j < 63; j++) {
            double a = v[j] - mean, b2 = v[j + 1] - mean;
            if ((a > 0.0 && b2 < 0.0) || (a < 0.0 && b2 > 0.0)) zc += 1.0;
        }
        zc /= 63.0;
        int idx = 0;
        fv[idx++] = mean;
        fv[idx++] = std;
        fv[idx++] = mx;
        fv[idx++] = mn;
        fv[idx++] = mx - mn;
        fv[idx++] = zc;
        for (int bi = 0; bi < 32; bi++) {
            int kbin = bi + 1;
            double re = 0.0, im = 0.0;
            for (int j = 0; j < 64; j++) {
                double ang = 2.0 * M_PI * (double)kbin * (double)j / 64.0;
                re += v[j] * cos(ang);
                im -= v[j] * sin(ang);
            }
            fv[idx++] = sqrt(re * re + im * im) / 64.0;
        }
        double score = (double)bias;
        for (int j = 0; j < (int)d; j++) {
            double fn = (fv[j] - (double)mu[j]) / (double)sig[j];
            score += (double)w[j] * fn;
        }
        unsigned char out = (score > (double)thr) ? 1u : 0u;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```