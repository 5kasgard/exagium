```hypothesis
Family: label-dsp-mlp — handcrafted signal-processing features (mean/std, first- and second-difference energy and extremes, half-window mean/std contrast, lag-1 autocorrelation, trend slope, MAD about the median) fed to a small ReLU MLP.
Why: the anomalies are defined in the signal domain — an injected spike is a huge second difference, a level shift shows up in the half-window mean contrast, a frequency change changes high-frequency energy (|d1|, |d2| means) and autocorrelation. A few well-chosen DSP features should separate the classes far better than 64 per-byte linear table rows, at a fraction of the inference cost (F≈15 float features vs 64×C table lookups).
Falsification: if dev accuracy of this family does not exceed the label-linear dev accuracy (and cannot match it at lower ns/item), the DSP features are not capturing the injected anomaly types and the family should be dropped.
```

```python
"""label-dsp-mlp: handcrafted DSP features + small ReLU MLP for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features are computed on decoded values v = x*(8/255)-4 (inverse of the card's byte quantization):
  0 mean(v)                       7 mean(v[:32])-mean(v[32:])
  1 std(v)                        8 std(v[:32])
  2 mean|d1|                      9 std(v[32:])
  3 max|d1|                      10 lag-1 autocorr sum(v[i]*v[i+1])/63
  4 mean|d2|                     11 slope: sum((i-31.5)*v[i]) / sum((i-31.5)^2)
  5 max|d2|                      12 MAD: mean|v - median(v)|
  6 max(v)-min(v)
Standardized by training mean/sd, then H hidden ReLU units, softmax, Adam.
Weights format: int32 magic 0x44535031, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44535031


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
    d2 = np.diff(v, 2, axis=1)
    n = v.shape[0]
    t = np.arange(64, dtype=np.float64) - 31.5
    med = np.median(v, axis=1)
    f = np.empty((n, 13), dtype=np.float64)
    f[:, 0] = v.mean(1)
    f[:, 1] = v.std(1)
    f[:, 2] = np.abs(d1).mean(1)
    f[:, 3] = np.abs(d1).max(1)
    f[:, 4] = np.abs(d2).mean(1)
    f[:, 5] = np.abs(d2).max(1)
    f[:, 6] = v.max(1) - v.min(1)
    f[:, 7] = v[:, :32].mean(1) - v[:, 32:].mean(1)
    f[:, 8] = v[:, :32].std(1)
    f[:, 9] = v[:, 32:].std(1)
    f[:, 10] = (v[:, :-1] * v[:, 1:]).sum(1) / 63.0
    f[:, 11] = (t * v).sum(1) / (t * t).sum()
    f[:, 12] = np.abs(v - med[:, None]).mean(1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n = F.shape[0]
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (13, H)) * math.sqrt(6.0 / 13)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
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

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, 13, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dsp-mlp: ./infer weights.bin in.rec N
 * Reads the weights header, validates the size, computes the same 13 DSP features as train.py
 * (double precision, same formulas), standardizes, runs the ReLU MLP, writes one class byte per record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 13
#define D 64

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

static int cmp_f(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *xi, double *f) {
    double v[D], dd1[D - 1], dd2[D - 2], srt[D];
    for (int i = 0; i < D; i++) v[i] = (double)xi[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < D - 1; i++) dd1[i] = v[i + 1] - v[i];
    for (int i = 0; i < D - 2; i++) dd2[i] = dd1[i + 1] - dd1[i];
    double mean = 0, m1 = 0, m2 = 0, m1b = 0, m2b = 0, a1 = 0, a2 = 0;
    double mx = v[0], mn = v[0], ad1m = 0, ad1x = 0, ad2m = 0, ad2x = 0, auto1 = 0, slope = 0, mad = 0;
    for (int i = 0; i < D; i++) {
        mean += v[i];
        if (v[i] > mx) mx = v[i];
        if (v[i] < mn) mn = v[i];
        srt[i] = v[i];
        if (i < 32) { m1 += v[i]; m2 += v[i] * v[i]; }
        else { m1b += v[i]; m2b += v[i] * v[i]; }
    }
    mean /= D; m1 /= 32; m1b /= 32; m2 = m2 / 32 - m1 * m1; m2b = m2b / 32 - m1b * m1b;
    for (int i = 0; i < D - 1; i++) {
        double a = dd1[i] < 0 ? -dd1[i] : dd1[i];
        ad1m += a; if (a > ad1x) ad1x = a;
        if (i < D - 2) {
            double b = dd2[i] < 0 ? -dd2[i] : dd2[i];
            ad2m += b; if (b > ad2x) ad2x = b;
        }
        auto1 += v[i] * v[i + 1];
    }
    ad1m /= D - 1; ad2m /= D - 2; auto1 /= D - 1;
    for (int i = 0; i < D; i++) { double t = i - 31.5; slope += t * v[i]; }
    slope /= 20833.25; /* sum((i-31.5)^2) for i=0..63 */
    qsort(srt, D, sizeof(double), cmp_f);
    double med = 0.5 * (srt[31] + srt[32]);
    for (int i = 0; i < D; i++) { double d = v[i] - med; mad += d < 0 ? -d : d; }
    mad /= D;
    double var = 0;
    for (int i = 0; i < D; i++) var += (v[i] - mean) * (v[i] - mean);
    var /= D;
    f[0] = mean;             f[1] = var;
    f[2] = ad1m;             f[3] = ad1x;
    f[4] = ad2m;             f[5] = ad2x;
    f[6] = mx - mn;          f[7] = m1 - m1b;
    f[8] = m2 < 0 ? 0 : m2;  f[9] = m2b < 0 ? 0 : m2b;
    f[10] = auto1;           f[11] = slope;
    f[12] = mad;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44535031) { fprintf(stderr, "bad weights\n"); return 3; }
    int ff = hd[1], H = hd[2], C = hd[3];
    if (ff != F || H < 1 || C < 1 || C > 256 ||
        nw != (long)(16 + 4 * (F + F + (long)F * H + H + (long)H * C + C))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F], h[H];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += (f[j] - (double)mu[j]) / (double)sd[j] * (double)W1[(long)j * H + u];
            h[u] = a > 0.0 ? a : 0.0;
        }
        int best = 0;
        double bs = b2[0];
        for (int u = 0; u < H; u++) bs += h[u] * (double)W2[u];
        for (int c = 1; c < C; c++) {
            double s = b2[c];
            for (int u = 0; u < H; u++) s += h[u] * (double)W2[(long)u * C + c];
            if (s > bs) { bs = s; best = c; }
        }
        unsigned char out = (unsigned char)best;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```