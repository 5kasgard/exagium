```hypothesis
Family: label-anofeat — deterministic hand-crafted signal-anomaly features (mean, std, rolling-median/mean residuals, diff stats, zero-crossing rate, half-window mean shift, linear-trend residual, plus two scale-normalized variants) fed to a small ReLU MLP with prevalence-matched class weighting.

Why it should win: the anomalies are defined in signal space (a +8sd spike, a +6sd level shift, a frequency change). A linear model on raw quantized bytes must learn basis functions for shift-invariant, phase-invariant events from only 4000 examples; the proposed features are already shift-invariant and expose exactly these events (rolling-median residual catches spikes, half-window shift catches level shifts, zero-crossings and second differences catch frequency changes). Balanced class weights put the decision threshold at the ~10% prevalence, which is accuracy-optimal. Inference is ~30 flops/item, cheaper than the 64x256 table lookups of label-linear.

Failure mode: if the dev accuracy does not exceed label-linear's (or majority's 90%) and features show no separation (train accuracy near prevalence), the feature set does not capture the injected anomaly types and the family should be dropped.
```

```python
"""label-anofeat: hand-crafted anomaly features + small ReLU MLP for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per window (double precision): mean, std, max|x-rolling median(5)|, std(diff), max|diff|,
max|2nd diff|, zero-crossing rate of diff, mean(first half)-mean(second half), max|residual from
linear fit|, max|x-rolling mean(5)|, and the median-residual and linear-residual normalized by std.
Weights: int32 magic 0x314F4E41, nF, H, C; float32 mu[nF], sd[nF], W1[nF*H], b1[H],
then W2[H*C], b2[C] (H>0) or W1[nF*C], b1[C] (H==0)."""
import json, math, struct, sys

import numpy as np

H = 12
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 800000, 200
MAGIC = 0x314F4E41


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = (X.astype(np.float64) + 0.5) / 255.0 * 8.0 - 4.0
    xp = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    w5 = np.lib.stride_tricks.sliding_window_view(xp, 5, axis=1)  # (n, 64, 5)
    rmed = np.median(w5, axis=2)
    rmean = w5.mean(axis=2)
    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    dm = np.arange(64) - 31.5
    denom = (dm * dm).sum()
    mx = x.mean(1, keepdims=True)
    slope = ((x - mx) * dm).sum(1, keepdims=True) / denom
    linres = np.abs(x - (mx + slope * dm)).max(1)
    zc = (d1[:, :-1] * d1[:, 1:] < 0).sum(1)
    sd = x.std(1)
    rmres = np.abs(x - rmed).max(1)
    F = np.stack([
        mx[:, 0], sd,
        rmres,
        d1.std(1), np.abs(d1).max(1), np.abs(d2).max(1),
        zc / 63.0,
        x[:, :32].mean(1) - x[:, 32:].mean(1),
        linres,
        np.abs(x - rmean).max(1),
        rmres / (sd + 0.01),
        linres / (sd + 0.01),
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    nF = F.shape[1]
    n = F.shape[0]
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.maximum(sd, 1e-6)
    Z = ((F - mu) / sd)

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (nF, H)) * math.sqrt(6.0 / nF))
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H))
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    npos = max(1, int((y == 1).sum()))
    nneg = max(1, int((y == 0).sum()))
    sw = np.where(y == 1, n / (2.0 * npos), n / (2.0 * nneg))
    sw = sw / sw.sum() * n

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], sw[idx]
            tot = ww.sum()

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return P * (ww / tot)[:, None]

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

    out = struct.pack("<4i", MAGIC, nF, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the same 12 anomaly features per 64-byte window as train.py (double precision),
 * z-scores them and runs a small ReLU MLP; output is one byte, the argmax class (first max wins).
 * Format: int32 magic 0x314F4E41, nF, H, C; float32 mu[nF], sd[nF], W1[nF*H], b1[H],
 * then W2[H*C], b2[C] (H>0) or W1[nF*C], b1[C] (H==0). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 64
#define MAXD 64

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

static void sort5(double *a, int n) {
    for (int i = 1; i < n; i++) {
        double v = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

static void features(const unsigned char *xb, int d, double *F, int nF) {
    double x[MAXD], xp[MAXD + 4], win[5], d1[MAXD - 1];
    for (int i = 0; i < d; i++) x[i] = ((double)xb[i] + 0.5) / 255.0 * 8.0 - 4.0;
    xp[0] = xp[1] = x[0];
    for (int i = 0; i < d; i++) xp[i + 2] = x[i];
    xp[d + 2] = xp[d + 3] = x[d - 1];
    double mean = 0.0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) var += (x[i] - mean) * (x[i] - mean);
    double sd = sqrt(var / d);
    double rmres = 0.0, smres = 0.0;
    for (int i = 0; i < d; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 2 > d - 1 ? d - 1 : i + 2;
        int m = 0;
        for (int j = lo; j <= hi; j++) win[m++] = xp[j + 2];
        sort5(win, m);
        double med = win[m / 2];
        double r = fabs(x[i] - med);
        if (r > rmres) rmres = r;
        double sm = 0.0;
        for (int j = lo; j <= hi; j++) sm += x[j];
        sm /= (hi - lo + 1);
        r = fabs(x[i] - sm);
        if (r > smres) smres = r;
    }
    for (int i = 0; i < d - 1; i++) d1[i] = x[i + 1] - x[i];
    double m1 = 0.0;
    for (int i = 0; i < d - 1; i++) m1 += d1[i];
    m1 /= (d - 1);
    double v1 = 0.0;
    for (int i = 0; i < d - 1; i++) v1 += (d1[i] - m1) * (d1[i] - m1);
    double sd1 = sqrt(v1 / (d - 1));
    double mxd1 = 0.0, mxd2 = 0.0;
    for (int i = 0; i < d - 1; i++) if (fabs(d1[i]) > mxd1) mxd1 = fabs(d1[i]);
    for (int i = 0; i < d - 2; i++) {
        double dd = fabs(d1[i + 1] - d1[i]);
        if (dd > mxd2) mxd2 = dd;
    }
    int zc = 0;
    for (int i = 0; i < d - 2; i++) if (d1[i] * d1[i + 1] < 0) zc++;
    double h1 = 0.0, h2 = 0.0;
    for (int i = 0; i < d / 2; i++) h1 += x[i];
    for (int i = d / 2; i < d; i++) h2 += x[i];
    h1 /= (d / 2); h2 /= (d - d / 2);
    double mi = (d - 1) / 2.0, dm2 = 0.0, num = 0.0;
    for (int i = 0; i < d; i++) { double dv = i - mi; dm2 += dv * dv; num += dv * (x[i] - mean); }
    double slope = num / dm2;
    double linres = 0.0;
    for (int i = 0; i < d; i++) {
        double r = fabs(x[i] - (mean + slope * (i - mi)));
        if (r > linres) linres = r;
    }
    int k = 0;
    F[k++] = mean;              F[k++] = sd;
    F[k++] = rmres;             F[k++] = sd1;
    F[k++] = mxd1;              F[k++] = mxd2;
    F[k++] = (double)zc / (d - 1);
    F[k++] = h1 - h2;
    F[k++] = linres;            F[k++] = smres;
    F[k++] = rmres / (sd + 0.01);
    F[k++] = linres / (sd + 0.01);
    while (k < nF) F[k++] = 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    if (N < 0) { fprintf(stderr, "bad N\n"); return 2; }
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x314F4E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int nF = hd[1], H = hd[2], C = hd[3];
    if (nF < 1 || nF > MAXF || C < 1 || C > 256 || H < 0 || H > 4096) { fprintf(stderr, "bad weights\n"); return 3; }
    long tail = H ? (long)H * C + C : (long)nF * C + C;
    if (nw != 16 + 4L * (2L * nF + (long)nF * H + H + tail)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + nF;
    const float *W1 = sd + nF;
    const float *b1 = W1 + (long)nF * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (H ? (long)H * C : (long)nF * C);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[MAXF], z[MAXF], hid[4096], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, 64, F, nF);
        for (int f = 0; f < nF; f++) z[f] = (F[f] - (double)mu[f]) / (double)sd[f];
        const double *s;
        if (H > 0) {
            for (int u = 0; u < H; u++) {
                double a = (double)b1[u];
                const float *w = W1 + (long)u * nF;
                for (int f = 0; f < nF; f++) a += z[f] * (double)w[f];
                hid[u] = a > 0.0 ? a : 0.0;
            }
            for (int c = 0; c < C; c++) {
                double a = (double)b2[c];
                const float *w = W2 + (long)c;
                for (int u = 0; u < H; u++) a += hid[u] * (double)w[(long)u * C];
                sc[c] = a;
            }
            s = sc;
        } else {
            for (int c = 0; c < C; c++) {
                double a = (double)b2[c];
                const float *w = W1 + (long)c * nF;
                for (int f = 0; f < nF; f++) a += z[f] * (double)w[f];
                sc[c] = a;
            }
            s = sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```