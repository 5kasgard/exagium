```hypothesis
Family "anostat": hand-crafted statistical features of the 64-sample window (level, spread, extrema,
first/second differences, spike score, segment mean shifts, zero-crossing counts and lag-1 autocorrelation
of full/first/second half, moments, linear-trend slope and detrended residual std, half-energy ratio),
standardized, fed to a small ReLU MLP (H=8) trained with Adam.
Why: the three anomaly types have direct feature correlates — spikes hit the spike/second-difference
features, level shifts hit segment-mean diffs, frequency changes hit zero-crossings/autocorrelation
contrast between halves — so a few dozen features should match the deep feature models (anofeat 0.9815,
feat-mlp 0.9860) while costing only a few thousand instructions per item (feature pass + tiny MLP),
targeting the accuracy-cost front near spec (0.9810 @ 7860). Failure would show as dev accuracy clearly
below 0.97 (features miss the anomaly manifolds) or cost above ~20k instr/item.
```

```python
"""anostat: statistical features of a fixed-size byte window + small ReLU MLP for label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (24, computed identically in infer.c, see FEATURES comment): mean, sd, min, max, max|x|,
mean/max |first diff|, max |x[i]-(x[i-1]+x[i+1])/2|, count |x-mean|>2, three 16-sample segment mean diffs,
zero-crossings (full, first half, second half) around each part's own mean, lag-1 autocorrelation (full,
first half, second half), mean x^3, mean x^4, least-squares slope vs time, detrended residual std,
second-half/first-half energy ratio, max |second difference|.
Weights: int32 magic 0x31464E41, F, H, C; float32 mu[F], isd[F], W1[F][W], b1[W]; if H: W2[H][C], b2[C].
"""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 8, 3e-3, 1e-4, 64, 600000, 150


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(B):
    B = B.astype(np.float64)
    x = (B - 127.5) / 31.875
    n, d = x.shape
    m = x.mean(1, keepdims=True)
    c = x - m
    sd = np.sqrt((c * c).mean(1)) + 1e-12
    d1 = np.diff(x, axis=1)
    sp = x[:, 1:-1] - 0.5 * (x[:, :-2] + x[:, 2:])
    seg = x.reshape(n, 4, d // 4).mean(2)
    t = np.arange(d, dtype=np.float64) - (d - 1) / 2.0
    slope = (x * t).sum(1) / (t * t).sum()
    r = x - slope[:, None] * t
    rstd = np.sqrt((r * r).mean(1))

    def zc(a):
        a = a - a.mean(1, keepdims=True)
        return (a[:, 1:] * a[:, :-1] < 0).sum(1).astype(np.float64)

    def ac(a):
        cc = a - a.mean(1, keepdims=True)
        return (cc[:, 1:] * cc[:, :-1]).sum(1) / ((cc * cc).sum(1) + 1e-30)

    h1, h2 = x[:, :d // 2], x[:, d // 2:]
    e1 = (h1 * h1).sum(1) + 1e-30
    e2 = (h2 * h2).sum(1) + 1e-30
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    cols = [x.mean(1), sd, x.min(1), x.max(1), np.abs(x).max(1),
            np.abs(d1).mean(1), np.abs(d1).max(1), np.abs(sp).max(1),
            (np.abs(c) > 2).sum(1).astype(np.float64),
            seg[:, 0] - seg[:, 1], seg[:, 1] - seg[:, 2], seg[:, 2] - seg[:, 3],
            zc(x), zc(h1), zc(h2), ac(x), ac(h1), ac(h2),
            (x ** 3).mean(1), (x ** 4).mean(1), slope, rstd, e2 / e1, np.abs(d2).max(1)]
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X[:1]).shape[1]
    Z = features(X).astype(np.float32)
    mu = Z.mean(0)
    sd = Z.std(0)
    sd[sd < 1e-12] = 1.0
    Zs = (Z - mu) / sd
    n, k = Zs.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            z, yy = Zs[idx], y[idx]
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
    out = struct.pack("<4i", 0x31464E41, F, H, C)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anostat: ./infer weights.bin in.rec N — computes the same 24 statistical features as train.py
 * (mean, sd, min, max, max|x|, mean/max |d1|, spike, cnt>|x-mean|>2, 3 segment diffs, zc full/h1/h2,
 *  ac full/h1/h2, mean x^3, mean x^4, slope, rstd, e2/e1, max|d2|), standardizes, tiny ReLU MLP, argmax. */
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

static double zc(const double *a, int n) {
    double m = 0; int c = 0;
    for (int i = 0; i < n; i++) m += a[i];
    m /= n;
    for (int i = 1; i < n; i++) if ((a[i] - m) * (a[i - 1] - m) < 0) c++;
    return (double)c;
}

static double ac(const double *a, int n) {
    double m = 0, num = 0, den = 0;
    for (int i = 0; i < n; i++) m += a[i];
    m /= n;
    for (int i = 0; i < n; i++) { double c = a[i] - m; den += c * c; }
    for (int i = 1; i < n; i++) num += (a[i] - m) * (a[i - 1] - m);
    return num / (den + 1e-30);
}

static void features(const unsigned char *b, int d, double *f) {
    double x[512];
    if (d > 512) d = 512;
    for (int i = 0; i < d; i++) x[i] = ((double)b[i] - 127.5) / 31.875;
    double m = 0, var = 0, mn = x[0], mx = x[0], ma = 0;
    for (int i = 0; i < d; i++) m += x[i];
    m /= d;
    for (int i = 0; i < d; i++) {
        double c = x[i] - m; var += c * c;
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        if (fabs(x[i]) > ma) ma = fabs(x[i]);
    }
    var /= d;
    double sd = sqrt(var) + 1e-12;
    double mad = 0, mxd = 0;
    for (int i = 0; i + 1 < d; i++) {
        double a = fabs(x[i + 1] - x[i]);
        mad += a; if (a > mxd) mxd = a;
    }
    mad /= (d - 1);
    double spm = 0, d2m = 0, cnt = 0;
    for (int i = 1; i + 1 < d; i++) {
        double s = fabs(x[i] - 0.5 * (x[i - 1] + x[i + 1]));
        if (s > spm) spm = s;
        double q = fabs(x[i + 1] - 2.0 * x[i] + x[i - 1]);
        if (q > d2m) d2m = q;
    }
    for (int i = 0; i < d; i++) if (fabs(x[i] - m) > 2) cnt += 1;
    int q = d / 4;
    double seg[4];
    for (int s = 0; s < 4; s++) {
        double sm = 0;
        for (int i = s * q; i < (s + 1) * q; i++) sm += x[i];
        seg[s] = sm / q;
    }
    int h = d / 2;
    double e1 = 1e-30, e2 = 1e-30;
    for (int i = 0; i < h; i++) e1 += x[i] * x[i];
    for (int i = h; i < d; i++) e2 += x[i] * x[i];
    double tsum = 0, xs = 0, m3 = 0, m4 = 0, rstd = 0;
    double c0 = (d - 1) / 2.0;
    for (int i = 0; i < d; i++) {
        double t = i - c0;
        tsum += t * t; xs += t * x[i];
        m3 += x[i] * x[i] * x[i];
        m4 += x[i] * x[i] * x[i] * x[i];
    }
    double slope = xs / tsum;
    for (int i = 0; i < d; i++) { double r = x[i] - slope * (i - c0); rstd += r * r; }
    rstd = sqrt(rstd / d);
    f[0] = m; f[1] = sd; f[2] = mn; f[3] = mx; f[4] = ma;
    f[5] = mad; f[6] = mxd; f[7] = spm; f[8] = cnt;
    f[9] = seg[0] - seg[1]; f[10] = seg[1] - seg[2]; f[11] = seg[2] - seg[3];
    f[12] = zc(x, d); f[13] = zc(x, h); f[14] = zc(x + h, d - h);
    f[15] = ac(x, d); f[16] = ac(x, h); f[17] = ac(x + h, d - h);
    f[18] = m3 / d; f[19] = m4 / d; f[20] = slope; f[21] = rstd; f[22] = e2 / e1; f[23] = d2m;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, F, H, C;
    memcpy(&mg, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (mg != 0x31464E41 || F < 1 || F > 4096 || C < 1 || C > 256 || H < 0 || H > 4096) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    long W = H ? H : C;
    if (nw != 16 + 4L * (2 * F + F * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *isd = mu + F;
    const float *W1 = isd + F, *b1 = W1 + (long)F * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *feat = malloc(sizeof(double) * F);
    double *acc = malloc(sizeof(double) * (W > C ? W : C));
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != F - F + 64 && (int)k != 64) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        features(xi, (int)k, feat);
        for (int w = 0; w < W; w++) {
            double a = b1[w];
            for (int j = 0; j < F; j++) a += ((float)feat[j] - mu[j]) * isd[j] * W1[(long)j * W + w];
            acc[w] = a;
        }
        const double *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                double hval = acc[u] > 0.0 ? acc[u] : 0.0;
                for (int c = 0; c < C; c++) s[c] += (float)(hval * W2[(long)u * C + c]);
            }
        }
        unsigned char best = 0;
        if (H) {
            for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        } else {
            for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        }
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```