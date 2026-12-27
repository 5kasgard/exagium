```hypothesis
Family: "label-featnet" — a hand-crafted signal-feature MLP for anomaly windows. Instead of raw byte lookup tables, extract 20 cheap deterministic features per 64-sample window (mean, sd, zero-crossing rate of the detrended signal, stats of a 3-tap leave-in residual [spike detector], first/second-difference stats [level-shift detector], per-segment means/sds and their spread [frequency/shift detector]), standardize them, and train a small ReLU MLP (H=8) with Adam. Anomalies here are local-structure events (spike, level shift, frequency change) that are far more separable in difference/residual/segment space than in raw per-position linear space, so it should beat label-linear's per-byte linear table while costing ~200 flops/item. If dev accuracy is below label-linear or equal with higher ns/item, the family fails.
```

```python
"""label-featnet: hand-crafted signal features + small ReLU MLP for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (20): mean, sd, zero-crossing rate of detrended signal, residual (v_t - (v_{t-1}+v_{t+1})/2)
absmean/max/sd/mean, first-difference absmean/max/sd, second-difference max, 4x16 segment means and sds,
spread of segment means. Standardized on train; MLP H=8, softmax CE, Adam lr 3e-3, L2 1e-4, batch 64.
Weights: int32 magic 0x46455431, 64, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 200
D, F = 64, 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = v.shape[0]
    mu = v.mean(1)
    sd = v.std(1)
    vm = v - mu[:, None]
    zcr = (vm[:, 1:] * vm[:, :-1] < 0).sum(1) / 63.0
    r = v[:, 1:-1] - 0.5 * (v[:, :-2] + v[:, 2:])
    d = v[:, 1:] - v[:, :-1]
    dd = d[:, 1:] - d[:, :-1]
    seg = v.reshape(n, 4, 16)
    sm = seg.mean(2)
    ss = seg.std(2)
    spread = sm.max(1) - sm.min(1)
    cols = [mu, sd, zcr,
            np.abs(r).mean(1), np.abs(r).max(1), r.std(1), r.mean(1),
            np.abs(d).mean(1), np.abs(d).max(1), d.std(1),
            np.abs(dd).max(1),
            sm[:, 0], sm[:, 1], sm[:, 2], sm[:, 3],
            ss[:, 0], ss[:, 1], ss[:, 2], ss[:, 3],
            spread]
    return np.stack(cols, axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    Zr = features(X)
    fmu = Zr.mean(0)
    fsd = Zr.std(0)
    fsd[fsd == 0] = 1.0
    Z = ((Zr - fmu) / fsd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46455431, D, F, H, C) if False else struct.pack("<5i", 0x46455431, D, F, H, C)
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featnet: ./infer weights.bin in.rec N
 * Recomputes the 20 signal features per 64-byte record and runs the small MLP.
 * Weights: int32 magic 0x46455431, D=64, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define F 20
#define H 8
#define C 2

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

static double mean(const double *v, int a, int b) {
    double s = 0; for (int i = a; i < b; i++) s += v[i];
    return s / (b - a);
}

static double sdv(const double *v, int a, int b, double m) {
    double s = 0; for (int i = a; i < b; i++) { double d = v[i] - m; s += d * d; }
    return sqrt(s / (b - a));
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "FET1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd0, hdD, hdF, hdH, hdC;
    memcpy(&hd0, wb, 4); memcpy(&hdD, wb + 4, 4); memcpy(&hdF, wb + 8, 4);
    memcpy(&hdH, wb + 12, 4); memcpy(&hdC, wb + 16, 4);
    if (hdD != D || hdF != F || hdH != H || hdC != C ||
        nw != 20 + 4L * (F + F + F * H + H + H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 20), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + F * H, *W2 = b1 + H, *b2 = W2 + H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[D], r[D], d[D], dd[D], feat[F], a[H], s[C];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int j = 0; j < D; j++) v[j] = xi[j] * (8.0 / 255.0) - 4.0;
        double m = mean(v, 0, D), sd0 = sdv(v, 0, D, m);
        int zc = 0;
        for (int j = 0; j + 1 < D; j++) if ((v[j] - m) * (v[j + 1] - m) < 0) zc++;
        for (int j = 1; j + 1 < D; j++) r[j - 1] = v[j] - 0.5 * (v[j - 1] + v[j + 1]);
        for (int j = 0; j + 1 < D; j++) d[j] = v[j + 1] - v[j];
        for (int j = 0; j + 1 < D - 1; j++) dd[j] = d[j + 1] - d[j];
        double rmu = mean(r, 0, D - 2), rsd = sdv(r, 0, D - 2, rmu);
        double rmax = fabs(r[0]), rab = 0;
        for (int j = 0; j < D - 2; j++) { double a2 = fabs(r[j]); if (a2 > rmax) rmax = a2; rab += a2; }
        rab /= (D - 2);
        double dmu = mean(d, 0, D - 1), dsd = sdv(d, 0, D - 1, dmu);
        double dmax = fabs(d[0]), dab = 0;
        for (int j = 0; j < D - 1; j++) { double a2 = fabs(d[j]); if (a2 > dmax) dmax = a2; dab += a2; }
        dab /= (D - 1);
        double ddmax = fabs(dd[0]);
        for (int j = 0; j < D - 2; j++) { double a2 = fabs(dd[j]); if (a2 > ddmax) ddmax = a2; }
        double sm[4], ss[4], smax = -1e30, smin = 1e30;
        for (int q = 0; q < 4; q++) {
            sm[q] = mean(v, q * 16, (q + 1) * 16);
            ss[q] = sdv(v, q * 16, (q + 1) * 16, sm[q]);
            if (sm[q] > smax) smax = sm[q];
            if (sm[q] < smin) smin = sm[q];
        }
        double f[F] = {m, sd0, (double)zc / 63.0, rab, rmax, rsd, rmu,
                       dab, dmax, dsd, ddmax,
                       sm[0], sm[1], sm[2], sm[3],
                       ss[0], ss[1], ss[2], ss[3],
                       smax - smin};
        for (int j = 0; j < F; j++) {
            double s0 = sd[j] > 0 ? sd[j] : 1.0f;
            feat[j] = (f[j] - (double)mu[j]) / s0;
        }
        for (int u = 0; u < H; u++) {
            double z = (double)b1[u];
            for (int j = 0; j < F; j++) z += feat[j] * (double)W1[j * H + u];
            a[u] = z > 0 ? z : 0;
        }
        for (int c = 0; c < C; c++) {
            double z = (double)b2[c];
            for (int u = 0; u < H; u++) z += a[u] * (double)W2[u * C + c];
            s[c] = z;
        }
        unsigned char best = 0;
        if (s[1] > s[0]) best = 1;
        unsigned char rec[1] = {best};
        unsigned char h4[4] = {1, 0, 0, 0};
        fwrite(h4, 1, 4, stdout);
        fwrite(rec, 1, 1, stdout);
    }
    free(wb); free(x);
    return 0;
}
```