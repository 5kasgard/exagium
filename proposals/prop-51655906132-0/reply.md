```hypothesis
Family: label-feat-mlp — a small fixed feature extractor over the 64-sample window (level stats, first/second
difference stats, max deviation from a 5-tap moving average, adjacent-quarter mean shift, max residual from a
linear trend, kurtosis of samples and differences, >3-sigma count, DFT peak location/peakiness for the full
window and each half) feeding a 16-unit ReLU MLP trained with weighted cross-entropy.
Why: the three anomaly types (spike, level shift, frequency change) are each nearly linearly separable in one
or two of these features, but not in the raw byte space that label-linear sees; frequency change in particular
needs the split-window spectral features. Feature standardization plus a hidden layer captures their
interactions. Cost stays low: ~3k sincos + O(d) work per item.
Falsification: if dev accuracy of this family does not exceed label-linear's on the same split (or match it at
lower ns/item), the engineered features do not beat raw-byte lookup tables here and the family should be dropped.
```

```python
"""Feature-engineered anomaly detector: handcrafted per-window signal features + 16-unit ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (18, float64, see feats()): mean, sd, max-mu, mu-min, max|d1|, sd(d1), mean|d1|,
max|v - moving_avg(5)|, max adjacent-quarter mean shift, max residual from linear trend, kurtosis(v),
kurtosis(d1), count(|v-mu|>3sd), DFT argmax freq (k=1..31, full window), argmax freq each half (k=1..15),
|half1-half2| freq, spectral peakiness. Weights file: int32 magic 0x46545231, F, H, C;
float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, WPOS = 1, 16, 3e-3, 1e-4, 64, 600000, 150, 2.0
D, F, MAGIC, CLS = 64, 18, 0x46545231, 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n = X.shape[0]
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    mu = v.mean(1)
    var = ((v - mu[:, None]) ** 2).mean(1)
    sd = np.sqrt(var)
    out = [mu, sd, v.max(1) - mu, mu - v.min(1)]
    diff = np.diff(v, axis=1)
    d1mu = diff.mean(1)
    d1var = ((diff - d1mu[:, None]) ** 2).mean(1)
    out += [np.abs(diff).max(1), np.sqrt(d1var), np.abs(diff).mean(1)]
    ma = np.empty_like(v)
    for i in range(D):
        ma[:, i] = v[:, max(0, i - 2):min(D, i + 3)].mean(1)
    out.append(np.abs(v - ma).max(1))
    q = v.reshape(n, 4, 16).mean(2)
    out.append(np.abs(np.diff(q, axis=1)).max(1))
    t = np.arange(D, dtype=np.float64)
    tmu, tc = t.mean(), t - t.mean()
    a = ((v - mu[:, None]) * tc).mean(1) / (tc ** 2).mean()
    b = mu - a * tmu
    out.append(np.abs(v - (a[:, None] * t + b[:, None])).max(1))
    out.append(((v - mu[:, None]) ** 4).mean(1) / (var ** 2 + 1e-12))
    out.append(((diff - d1mu[:, None]) ** 4).mean(1) / (d1var ** 2 + 1e-12))
    out.append((np.abs(v - mu[:, None]) > 3.0 * sd[:, None]).sum(1).astype(np.float64))
    kf = np.arange(1, 32)
    ang = 2 * np.pi * np.outer(kf, np.arange(D)) / D
    mag = np.hypot(v @ np.cos(ang).T, v @ np.sin(ang).T)
    out.append((mag.argmax(1) + 1).astype(np.float64))
    half = []
    for lo in (0, 32):
        vh = v[:, lo:lo + 32]
        ang2 = 2 * np.pi * np.outer(np.arange(1, 16), np.arange(32)) / 32
        half.append(np.hypot(vh @ np.cos(ang2).T, vh @ np.sin(ang2).T).argmax(1) + 1)
    out += [half[0].astype(np.float64), half[1].astype(np.float64),
            np.abs(half[0] - half[1]).astype(np.float64)]
    out.append(mag.max(1) / (mag.mean(1) + 1e-9))
    return np.stack(out, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D and card["classes"] == CLS
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Fv = feats(X)
    mu, sd = Fv.mean(0), Fv.std(0)
    sd[sd < 1e-8] = 1.0
    Z = np.clip((Fv - mu) / sd, -10.0, 10.0).astype(np.float32)
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, CLS)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(CLS, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    sw = np.where(y == 1, WPOS, 1.0).astype(np.float32)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, w = Z[idx], y[idx], sw[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P * w[:, None] / w.sum()).astype(np.float32)

            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, vv = state[i]
                m *= 0.9; m += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, CLS)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-engineered anomaly detector: ./infer weights.bin in.rec N
 * Recomputes the 18 handcrafted features (see train.py), standardizes, runs a ReLU MLP, argmax class.
 * Format: int32 magic 0x46545231, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define FEXP 18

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

static void features(const unsigned char *b, double *f) {
    double v[D], diff[D - 1], mu = 0, var = 0, mx = -1e30, mn = 1e30;
    for (int i = 0; i < D; i++) { v[i] = b[i] * (8.0 / 255.0) - 4.0; mu += v[i]; if (v[i] > mx) mx = v[i]; if (v[i] < mn) mn = v[i]; }
    mu /= D;
    for (int i = 0; i < D; i++) var += (v[i] - mu) * (v[i] - mu);
    var /= D;
    double sd = sqrt(var), k4 = 0;
    for (int i = 0; i < D; i++) { double d = v[i] - mu; k4 += d * d * d * d; }
    k4 /= D * (var * var + 1e-12);
    double d1mu = 0, d1var = 0, d1max = 0, d1mad = 0, d1k4 = 0, d2max = 0;
    int nd = D - 1;
    for (int i = 0; i < nd; i++) { diff[i] = v[i + 1] - v[i]; d1mu += diff[i]; }
    d1mu /= nd;
    for (int i = 0; i < nd; i++) {
        double d = diff[i] - d1mu, a = fabs(diff[i]);
        d1var += d * d; if (a > d1max) d1max = a; d1mad += a;
    }
    d1var /= nd; d1mad /= nd;
    for (int i = 0; i < nd; i++) { double d = diff[i] - d1mu; d1k4 += d * d * d * d; }
    d1k4 /= nd * (d1var * d1var + 1e-12);
    for (int i = 0; i + 2 < D; i++) { double a = fabs(v[i + 2] - 2 * v[i + 1] + v[i]); if (a > d2max) d2max = a; }
    double rmax = 0;
    for (int i = 0; i < D; i++) {
        int lo = i - 2 > 0 ? i - 2 : 0, hi = i + 3 < D ? i + 3 : D, cnt = hi - lo;
        double m = 0;
        for (int j = lo; j < hi; j++) m += v[j];
        m /= cnt;
        double a = fabs(v[i] - m);
        if (a > rmax) rmax = a;
    }
    double qm[4];
    for (int q = 0; q < 4; q++) {
        double m = 0;
        for (int i = 0; i < 16; i++) m += v[q * 16 + i];
        qm[q] = m / 16;
    }
    double qmax = 0;
    for (int q = 0; q < 3; q++) { double a = fabs(qm[q + 1] - qm[q]); if (a > qmax) qmax = a; }
    double tmu = (D - 1) / 2.0, tc = 0;
    for (int i = 0; i < D; i++) tc += (i - tmu) * (i - tmu);
    tc /= D;
    double cov = 0;
    for (int i = 0; i < D; i++) cov += (v[i] - mu) * (i - tmu);
    cov /= D;
    double a = cov / tc, bb = mu - a * tmu, linmax = 0;
    for (int i = 0; i < D; i++) { double r = fabs(v[i] - (a * i + bb)); if (r > linmax) linmax = r; }
    int spikes = 0;
    for (int i = 0; i < D; i++) if (fabs(v[i] - mu) > 3.0 * sd) spikes++;
    int kfull = 1, kh1 = 1, kh2 = 1;
    double best = -1, magsum = 0;
    for (int k = 1; k <= 31; k++) {
        double re = 0, im = 0;
        for (int i = 0; i < D; i++) {
            double th = 2.0 * M_PI * k * i / D;
            re += v[i] * cos(th); im += v[i] * sin(th);
        }
        double mg = sqrt(re * re + im * im);
        magsum += mg;
        if (mg > best) { best = mg; kfull = k; }
    }
    double peak = best / (magsum / 31.0 + 1e-9);
    double h[2] = {0, 0};
    for (int half = 0; half < 2; half++) {
        const double *vh = v + half * 32;
        double hb = -1;
        for (int k = 1; k <= 15; k++) {
            double re = 0, im = 0;
            for (int i = 0; i < 32; i++) {
                double th = 2.0 * M_PI * k * i / 32;
                re += vh[i] * cos(th); im += vh[i] * sin(th);
            }
            double mg = sqrt(re * re + im * im);
            if (mg > hb) { hb = mg; if (half == 0) kh1 = k; else kh2 = k; }
        }
        h[half] = hb;
    }
    double fs[FEXP] = {mu, sd, mx - mu, mu - mn, d1max, sqrt(d1var), d1mad, rmax, qmax,
                       linmax, k4, d1k4, (double)spikes, (double)kfull, (double)kh1,
                       (double)kh2, fabs((double)kh1 - (double)kh2), peak};
    (void)d2max; (void)h[0]; (void)h[1];
    for (int j = 0; j < FEXP; j++) f[j] = fs[j];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    if (nw < 0) return 3;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x46545231) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != FEXP || H < 1 || C != 2 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hid = malloc(sizeof(float) * H), *sc = malloc(sizeof(float) * C);
    double f[FEXP];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            for (int j = 0; j < F; j++) {
                double s = sd[j] < 1e-8f ? 1.0 : sd[j];
                double z = (f[j] - mu[j]) / s;
                if (z > 10) z = 10; if (z < -10) z = -10;
                a += z * W1[(long)j * H + h];
            }
            hid[h] = a > 0 ? (float)a : 0.0f;
        }
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int h = 0; h < H; h++)
            for (int c = 0; c < C; c++) sc[c] += hid[h] * W2[(long)h * C + c];
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```