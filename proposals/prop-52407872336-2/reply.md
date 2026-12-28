```hypothesis
Family: statfeat — a fixed set of 12 interpretable per-window statistics (mean, std, min, max, mean |first difference|, max |second difference|, first-half minus second-half mean, max |x - median| (spike), lag-1 autocorrelation, least-squares slope, diff-variance/variance ratio, skewness of |x-mean|), z-scored, fed to a small 8-unit ReLU MLP. The three anomaly types are exactly what these statistics detect: spikes hit m2/spike/skew, level shifts hit half/slope, frequency changes hit mad/vdx/autocorr. A tiny model on 12 features should match label-linear's accuracy near the 0.98 feature-engineering front (spec: 0.9810) at far lower cost than the 493588-instr feat-mlp point, because inference is O(64 + 12*8) instead of table lookups over 64*256 floats. It does not work if the quantized byte data hides these signals or the classes are not separable in this feature space; then dev accuracy will sit at or below the ~0.90 majority-adjacent floor and the family should be dropped.
```
```python
"""statfeat: 12 per-window statistics + tiny ReLU MLP for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, single thread, numpy only)
Weights: int32 magic 0x53544131, nf, H, C; float32 mu[nf], sd[nf], W1[nf][W], b1[W];
if H: float32 W2[H][C], b2[C]  (W = H, or C for the linear case)."""
import json, math, struct, sys

import numpy as np

H = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    mean = V.mean(1)
    dm = V - mean[:, None]
    var = (dm * dm).mean(1)
    std = np.sqrt(var)
    mn = V.min(1)
    mx = V.max(1)
    d = np.diff(V, axis=1)
    mad = np.abs(d).mean(1)
    d2 = V[:, 2:] - 2.0 * V[:, 1:-1] + V[:, :-2]
    m2 = np.abs(d2).max(1)
    half = V[:, :32].mean(1) - V[:, 32:].mean(1)
    med = np.median(V, axis=1)
    spike = np.abs(V - med[:, None]).max(1)
    ssum = (dm * dm).sum(1)
    denom = np.where(ssum == 0, 1.0, ssum * 63.0)
    ac = (dm[:, :-1] * dm[:, 1:]).sum(1) / denom
    ic = np.arange(V.shape[1], dtype=np.float64) - (V.shape[1] - 1) / 2.0
    slope = (dm @ ic) / (ic * ic).sum()
    vdx = (d * d).mean(1) / (var + 1e-9)
    skew = (np.abs(dm) ** 3).mean(1) / (std ** 3 + 1e-9)
    return np.stack([mean, std, mn, mx, mad, m2, half, spike, ac, slope, vdx, skew], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = feats(V)
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    Z = ((F - mu) / sd).astype(np.float32)
    n, nf = Z.shape
    rng = np.random.default_rng(SEED)
    W = H if H else C
    W1 = (rng.uniform(-1, 1, (nf, W)) * math.sqrt(6.0 / nf)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    params = [W1, b1]
    if H:
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params += [W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x53544131, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* statfeat: 12 window statistics + tiny MLP. ./infer weights.bin in.rec N
 * Weight format: see train.py (magic 0x53544131). Output: one byte class index per record. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

/* order must match train.py feats(): mean, std, mn, mx, mad, m2, half, spike, ac, slope, vdx, skew */
static void features(const unsigned char *xb, int d, double *f) {
    double v[256], mean = 0, var = 0, madd = 0, madd2 = 0, m2 = 0, skew = 0, num = 0;
    if (d > 256) d = 256;
    for (int i = 0; i < d; i++) { v[i] = xb[i] * 8.0 / 255.0 - 4.0; mean += v[i]; }
    mean /= d;
    for (int i = 0; i < d; i++) { double t = v[i] - mean; var += t * t; }
    var /= d;
    double std = sqrt(var);
    double mn = v[0], mx = v[0];
    for (int i = 0; i < d; i++) {
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
        double t = fabs(v[i] - mean);
        skew += t * t * t;
    }
    skew = skew / d / (std * std * std + 1e-9);
    for (int i = 1; i < d; i++) {
        double a = fabs(v[i] - v[i - 1]);
        madd += a; madd2 += a * a;
    }
    madd /= (d - 1); madd2 /= (d - 1);
    for (int i = 1; i < d - 1; i++) {
        double q = fabs(v[i + 1] - 2.0 * v[i] + v[i - 1]);
        if (q > m2) m2 = q;
    }
    double half = 0;
    int h = d / 2;
    for (int i = 0; i < h; i++) half += v[i] - v[i + h];
    half /= h;
    double tmp[256];
    memcpy(tmp, v, sizeof(double) * d);
    qsort(tmp, d, sizeof(double), cmpd);
    double med = (tmp[d / 2 - 1] + tmp[d / 2]) / 2.0;
    double spike = 0;
    for (int i = 0; i < d; i++) { double t = fabs(v[i] - med); if (t > spike) spike = t; }
    double ssum = var * d;
    if (ssum > 0) {
        for (int i = 0; i < d - 1; i++) num += (v[i] - mean) * (v[i + 1] - mean);
    }
    double ac = ssum > 0 ? num / (ssum * (d - 1)) : 0.0;
    double slope = 0, icss = 0;
    for (int i = 0; i < d; i++) {
        double ic = i - (d - 1) / 2.0;
        slope += (v[i] - mean) * ic;
        icss += ic * ic;
    }
    slope /= icss;
    double vdx = madd2 / (var + 1e-9);
    f[0] = mean; f[1] = std; f[2] = mn; f[3] = mx; f[4] = madd; f[5] = m2;
    f[6] = half; f[7] = spike; f[8] = ac; f[9] = slope; f[10] = vdx; f[11] = skew;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544131) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (nf != 12 || C < 1 || C > 256 || H < 0 || H > 4096 ||
        nw != 16 + 4L * (2L * nf + (long)nf * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * W;
    const float *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[12], z[12], acc[4096], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != nf * 0 + (int)k || (int)k < 1) { fprintf(stderr, "bad item %ld\n", i); return 3; }
        features(xi, (int)k, f);
        for (int j = 0; j < nf; j++) z[j] = (f[j] - (double)mu[j]) / (double)sd[j];
        for (int w = 0; w < W; w++) {
            double a = (double)b1[w];
            for (int j = 0; j < nf; j++) a += z[j] * (double)W1[(long)j * W + w];
            acc[w] = a;
        }
        const double *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = (double)b2[c];
            for (int u = 0; u < H; u++) {
                double hh = acc[u] > 0.0 ? acc[u] : 0.0;
                for (int c = 0; c < C; c++) s[c] += hh * (double)W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```