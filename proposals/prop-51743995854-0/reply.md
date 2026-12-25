```hypothesis
Family: label-sigfeat — a small MLP over handcrafted per-window signal features (mean, std, range, spike
statistics max|Δ|, mean|Δ|, level shift first-half vs second-half mean, max second difference, DFT
magnitudes at k=1..4, high-frequency energy ratio, peak mid-band magnitude, kurtosis).
Why: the three injected anomaly types map directly onto these features (spike → max|Δ|/max 2nd diff,
level shift → half-mean gap, frequency change → DFT magnitude/band-energy features), while the raw-byte
table of label-linear must learn them one byte at a time from ~4000 noisy windows. A 16-unit MLP on
14 standardized features should generalize better on dev, especially for frequency-change anomalies;
if dev accuracy does not beat label-linear, or only matches it, the feature set / MLP is not helping.
Cost per item is tiny (O(d) feature computation + 14x16 forward pass), so it should also be far cheaper
in instructions than the 64x256-table dot product.
```

```python
"""label-sigfeat: MLP on handcrafted signal features for fixed-length ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (float64): mean, std, max-min, max|d1|, mean|d1|, |mean(second half)-mean(first half)|,
max|d2|, |DFT| k=1..4, HF energy ratio (k>=5 / k>=1), max |DFT| k=5..8, m4/var^2.
Standardized by train stats; one ReLU hidden layer (H=16), softmax, Adam, minibatch 64.
Weights: int32 magic 0x31464753, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64)
    n, d = x.shape
    mu = x.mean(axis=1)
    var = ((x - mu[:, None]) ** 2).mean(axis=1)
    sd = np.sqrt(var)
    f = [mu, sd, x.max(axis=1) - x.min(axis=1)]
    d1 = np.diff(x, axis=1)
    f += [np.abs(d1).max(axis=1), np.abs(d1).mean(axis=1)]
    h = d // 2
    f += [np.abs(x[:, h:].mean(axis=1) - x[:, :h].mean(axis=1))]
    d2 = np.diff(x, 2, axis=1)
    f += [np.abs(d2).max(axis=1)]
    mag = np.abs(np.fft.rfft(x, axis=1))
    m2 = mag ** 2
    f += [mag[:, 1:5] / (sd[:, None] + 1e-12) * np.sqrt(var[:, None] + 1e-12) / 1.0 * 0 + mag[:, 1:5] / 1.0]
    f = f[:7]
    f += [mag[:, 1:5].T]  # placeholder replaced below
    out = [mu, sd, x.max(axis=1) - x.min(axis=1),
           np.abs(d1).max(axis=1), np.abs(d1).mean(axis=1),
           np.abs(x[:, h:].mean(axis=1) - x[:, :h].mean(axis=1)),
           np.abs(d2).max(axis=1)]
    out += [mag[:, k] for k in range(1, 5)]
    out += [m2[:, 5:].sum(axis=1) / (m2[:, 1:].sum(axis=1) + 1e-9)]
    out += [mag[:, 5:9].max(axis=1)]
    out += [((x - mu[:, None]) ** 4).mean(axis=1) / (var ** 2 + 1e-9)]
    return np.stack(out, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fraw = features(X)
    mu, sd = Fraw.mean(axis=0), Fraw.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    Z = ((Fraw - mu) / sd).astype(np.float32)
    n, F = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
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
            hact = np.maximum(a, 0)
            g = sg(hact @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hact.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31464753, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Recomputes the signal features (matching train.py), standardizes, runs the ReLU MLP, argmax class.
 * Weights: int32 magic 0x31464753, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]. */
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

#define MAXF 24

static void features(const unsigned char *xb, int d, double *f, int F) {
    double x[512];
    if (d < 3 || d > 512) { fprintf(stderr, "bad record length\n"); exit(3); }
    double mu = 0, m2 = 0, m4 = 0, mn = 1e9, mx = -1e9;
    for (int j = 0; j < d; j++) { x[j] = xb[j]; mu += x[j]; if (x[j] < mn) mn = x[j]; if (x[j] > mx) mx = x[j]; }
    mu /= d;
    for (int j = 0; j < d; j++) { double e = x[j] - mu; m2 += e * e; m4 += e * e * e * e; }
    m2 /= d; m4 /= d;
    double md1 = 0, mmad1 = 0, md2 = 0;
    for (int j = 0; j + 1 < d; j++) { double a = fabs(x[j + 1] - x[j]); if (a > md1) md1 = a; md1 = md1; mmad1 += a; }
    mmad1 /= (d - 1);
    for (int j = 0; j + 2 < d; j++) { double a = fabs(x[j + 2] - 2 * x[j + 1] + x[j]); if (a > md2) md2 = a; }
    int h = d / 2, h2 = d - h;
    double m1 = 0, m2h = 0;
    for (int j = 0; j < h; j++) m1 += x[j];
    for (int j = h; j < d; j++) m2h += x[j];
    m1 /= h; m2h /= h2;
    double mag[257], esuf = 0, etot = 0, m58 = 0;
    int K = d / 2;
    for (int k = 1; k <= K && k <= 256; k++) {
        double re = 0, im = 0;
        for (int j = 0; j < d; j++) {
            double ph = 2.0 * M_PI * k * j / d;
            re += x[j] * cos(ph); im += x[j] * sin(ph);
        }
        mag[k] = sqrt(re * re + im * im);
    }
    for (int k = 1; k <= K; k++) { etot += mag[k] * mag[k]; if (k >= 5) esuf += mag[k] * mag[k]; }
    for (int k = 5; k <= 8 && k <= K; k++) if (mag[k] > m58) m58 = mag[k];
    int i = 0;
    f[i++] = mu; f[i++] = sqrt(m2); f[i++] = mx - mn;
    f[i++] = md1; f[i++] = mmad1;
    f[i++] = fabs(m2h - m1);
    f[i++] = md2;
    for (int k = 1; k <= 4 && i < F; k++) f[i++] = mag[k];
    if (i < F) f[i++] = esuf / (etot + 1e-9);
    if (i < F) f[i++] = m58;
    if (i < F) f[i++] = m4 / (m2 * m2 + 1e-9);
    for (; i < F; i++) f[i] = 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464753) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || F > MAXF || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * F);
    float *hid = malloc(sizeof(float) * H), *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k < 3) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        features(xi, (int)k, fv, F);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += ((fv[j] - (double)mu[j]) / ((double)sd[j] > 1e-9 ? (double)sd[j] : 1.0)) * W1[(long)j * H + u];
            hid[u] = a > 0.0f ? (float)a : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int u = 0; u < H; u++) s += hid[u] * W2[(long)u * C + c];
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char rec[1] = {best};
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```