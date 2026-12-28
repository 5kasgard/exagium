```hypothesis
Family: "statfeat-mlp" — a fixed, interpretable feature extractor for 64-sample anomaly windows
(mean/std/skew/kurtosis, diff stats, half-window level shift and variance ratio, linear-detrend residual
stats, post-detrend spike and high-frequency stats), then a small ReLU MLP trained with Adam on those ~16
features. Anomalies here are injected point/level/frequency events, so they live almost entirely in these
robust statistics, not in the raw waveform shape that label-linear must learn byte-by-byte; a 16-dim input
lets a tiny MLP separate the three anomaly types from clean sinusoids with far fewer parameters. Cost per
item is ~1-2k instructions (feature sweep + 16x16 head), well below label-linear's per-item cost. Failure
mode: if the injected anomalies are not captured by these statistics (e.g. subtle freq changes needing
true spectral features), dev accuracy will stall near the majority floor / below label-linear; that result
would falsify the hypothesis.
```

```python
"""statfeat-mlp: fixed robust-statistics feature extractor + small ReLU MLP for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (float64, computed identically in infer.c): 16 per-window statistics (moments, diff stats, level
shift, variance ratio, linear-detrend residual stats, spike and high-freq stats). Z-scored by train mu/sd,
then one hidden ReLU layer, softmax, weighted cross-entropy, Adam lr 3e-3, L2 1e-4, batch 64.
weights.bin: int32 magic 0x53464133, F, H, C; float32 mu[F], sd[F], W1[F*H] (row-major f-major), b1[H],
W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

F, H = 16, 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 200
MAGIC = 0x53464133


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    """X: (n, 64) float64 in signal units (dequantized from bytes). Returns (n, F)."""
    n, d = X.shape
    t = np.arange(d, dtype=np.float64)
    t = (t - t.mean()) / t.std()
    tt = (t * t).sum()
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1) + 1e-9
    zs = (X - mu) / sd[:, None]
    slope = (X - mu)[:, 0] * 0.0 + (X @ t - X.sum(1) * t.mean()) / tt  # centered t: slope = (X-mu)@t / tt
    r = (X - mu) - slope[:, None] * t * 0.0 - slope[:, None] * (t - 0.0)  # residual, t already centered
    r = (X - mu) - slope[:, None] * t
    dif = np.diff(X, axis=1)
    dr = np.diff(r, axis=1)
    med = np.median(r, axis=1, keepdims=True)
    h1, h2 = X[:, : d // 2], X[:, d // 2:]
    return np.stack([
        mu[:, 0],                       # 0 mean
        sd,                             # 1 std
        np.abs(X - mu).max(axis=1),     # 2 max abs deviation
        np.abs(X - mu).mean(axis=1),    # 3 mean abs deviation
        (zs ** 3).mean(axis=1),         # 4 skewness
        (zs ** 4).mean(axis=1),         # 5 kurtosis
        np.abs(dif).max(axis=1),        # 6 max first difference (spike)
        np.abs(dif).mean(axis=1),       # 7 mean abs first difference
        dif.std(axis=1) + 1e-9,         # 8 diff std
        h2.mean(axis=1) - h1.mean(axis=1),                              # 9 level shift
        np.log((h2.std(axis=1) + 1e-6) / (h1.std(axis=1) + 1e-6)),      # 10 log variance ratio
        np.abs(r).max(axis=1),          # 11 max detrended residual
        r.std(axis=1) + 1e-9,           # 12 residual std (smooth fit quality / freq change)
        np.abs(r - med).max(axis=1),    # 13 max residual vs median (spike, robust)
        np.abs(dr).max(axis=1),         # 14 max residual jump
        np.abs(dr).mean(axis=1),        # 15 mean residual jump (high-freq energy)
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    X = X * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    Fv = features(X)
    mu, sd = Fv.mean(axis=0), Fv.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = ((Fv - mu) / sd).astype(np.float32)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    wc = np.sqrt(n / (C * np.maximum(cnt, 1.0)))
    sw = wc[y].astype(np.float32)

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    tstep = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], sw[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P * ww[:, None] / ww.sum()).astype(np.float32)

            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            tstep += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** tstep)) / (np.sqrt(v / (1 - 0.999 ** tstep)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* statfeat-mlp inference: ./infer weights.bin in.rec N
 * Recomputes the same 16 features as train.py (float64 in C), z-scores with stored mu/sd, runs the
 * ReLU MLP, writes one byte per record (argmax class, first max wins).
 * Weights: int32 magic 0x53464133, F, H, C; f32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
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

#define FEAT 16

/* median of r[0..n-1] via sort of a scratch copy (n small). */
static double median_of(const double *r, int n, double *tmp) {
    memcpy(tmp, r, sizeof(double) * (size_t)n);
    for (int i = 1; i < n; i++) { double v = tmp[i]; int j = i - 1;
        while (j >= 0 && tmp[j] > v) { tmp[j + 1] = tmp[j]; j--; } tmp[j + 1] = v; }
    return n & 1 ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
}

static void compute_features(const unsigned char *b, int d, double *f) {
    double x[256], r[256], tmp[256], dif[255], dr[255];
    if (d > 256) d = 256;
    double inv = 8.0 / 255.0;
    for (int i = 0; i < d; i++) x[i] = b[i] * inv - 4.0;
    double mean = 0.0; for (int i = 0; i < d; i++) mean += x[i]; mean /= d;
    double var = 0.0; for (int i = 0; i < d; i++) { double e = x[i] - mean; var += e * e; }
    double sd = sqrt(var / d) + 1e-9;
    double sk = 0.0, ku = 0.0, mad = 0.0, mx = 0.0;
    for (int i = 0; i < d; i++) {
        double z = (x[i] - mean) / sd, e = x[i] - mean, ae = fabs(e);
        sk += z * z * z; ku += z * z * z * z; mad += ae; if (ae > mx) mx = ae;
    }
    sk /= d; ku /= d; mad /= d;
    for (int i = 0; i + 1 < d; i++) dif[i] = x[i + 1] - x[i];
    double dmax = 0.0, dmean = 0.0, dvar = 0.0;
    for (int i = 0; i + 1 < d; i++) { double a = fabs(dif[i]); dmean += a; if (a > dmax) dmax = a; }
    dmean /= (d - 1);
    for (int i = 0; i + 1 < d; i++) { double e = dif[i] - dmean; dvar += e * e; }
    double dsd = sqrt(dvar / (d - 1)) + 1e-9;
    int h = d / 2;
    double m1 = 0.0, m2 = 0.0, v1 = 0.0, v2 = 0.0;
    for (int i = 0; i < h; i++) m1 += x[i]; m1 /= h;
    for (int i = h; i < d; i++) m2 += x[i]; m2 /= (d - h);
    for (int i = 0; i < h; i++) { double e = x[i] - m1; v1 += e * e; }
    for (int i = h; i < d; i++) { double e = x[i] - m2; v2 += e * e; }
    double s1 = sqrt(v1 / h) + 1e-6, s2 = sqrt(v2 / (d - h)) + 1e-6;
    /* linear detrend on centered t */
    double tc = 0.0, tv = 0.0;
    for (int i = 0; i < d; i++) { double t = i - (d - 1) / 2.0; tc += t; tv += t * t; }
    tc /= d;
    double num = 0.0;
    for (int i = 0; i < d; i++) { double t = i - (d - 1) / 2.0; num += (x[i] - mean) * t; }
    double slope = num / tv;
    for (int i = 0; i < d; i++) r[i] = (x[i] - mean) - slope * (i - (d - 1) / 2.0);
    double rmax = 0.0, rvar = 0.0;
    for (int i = 0; i < d; i++) { double a = fabs(r[i]); if (a > rmax) rmax = a; rvar += r[i] * r[i]; }
    double rsd = sqrt(rvar / d) + 1e-9;
    double med = median_of(r, d, tmp);
    double medmax = 0.0;
    for (int i = 0; i < d; i++) { double a = fabs(r[i] - med); if (a > medmax) medmax = a; }
    for (int i = 0; i + 1 < d; i++) dr[i] = r[i + 1] - r[i];
    double drmax = 0.0, drmean = 0.0;
    for (int i = 0; i + 1 < d; i++) { double a = fabs(dr[i]); drmean += a; if (a > drmax) drmax = a; }
    drmean /= (d - 1);
    f[0] = mean; f[1] = sd; f[2] = mx; f[3] = mad; f[4] = sk; f[5] = ku;
    f[6] = dmax; f[7] = dmean; f[8] = dsd;
    f[9] = m2 - m1; f[10] = log(s2 / s1);
    f[11] = rmax; f[12] = rsd; f[13] = medmax; f[14] = drmax; f[15] = drmean;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char hdr[4] = {(unsigned char)(k & 255), (unsigned char)(k >> 8 & 255),
                            (unsigned char)(k >> 16 & 255), (unsigned char)(k >> 24)};
    fwrite(hdr, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != (int32_t)0x53464133) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || F > 1024 || H < 1 || H > 1024 || C < 1 || C > 256 ||
        nw != 16 + 4L * (3L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * (size_t)F);
    float *acc = malloc(sizeof(float) * (size_t)H), *s = malloc(sizeof(float) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64 || k < 2) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, (int)k, fv);
        for (int u = 0; u < H; u++) acc[u] = b1[u];
        for (int j = 0; j < F; j++) {
            double z = (fv[j] - (double)mu[j]) / ((double)sd[j] != 0.0 ? (double)sd[j] : 1.0);
            const float *w = W1 + (long)j * H;
            for (int u = 0; u < H; u++) acc[u] += (float)z * w[u];
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float h = acc[u] > 0.0f ? acc[u] : 0.0f;
            if (h != 0.0f) for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```