```hypothesis
Family: feat-spec — a hand-crafted temporal + spectral feature set (first/second differences, residual from a
centered 5-sample moving average, 12 normalized DFT magnitudes via a cos/sin table stored in the weights, and a
high/low band energy ratio) z-scored and fed to a small ReLU MLP with class weighting.
Why it should do well: the three anomaly types have direct signatures — a spike gives huge |d1|/|d2| and a large
moving-average residual; a level shift gives a sustained residual; a frequency change redistributes DFT energy to
higher k, which the band ratio exposes. Anofeat-style feature families already reached 0.9815 while plain linear
on raw bytes sits near 0.9595, so features plus a tiny nonlinear head should beat label-linear at similar or lower
cost (the cos/sin table avoids trig in infer.c; ~2–3k ops/item). Class weighting handles the 10% imbalance.
Hyperparameters (class weight, hidden width) are chosen on the card's tuning split only.
What would show it does not: if tuning-split accuracy never exceeds the majority floor plus ~4 points, or dev
accuracy stays at or below label-linear's, the signatures are not captured by these features.
```

```python
"""feat-spec: hand-crafted temporal + spectral features -> small ReLU MLP for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (float64): mean, std, min, max, range; max/mean/std of first diffs, max|d2|, counts |d1|,|d2|>3;
residual vs centered 5-sample moving average: max/mean/std, count>3; 12 DFT magnitudes (mean-removed,
normalized by 64) via cos/sin tables stored in the weights; high/low band energy ratio.
Weights: int32 magic 0x31534641, nf, H, C, NK; float64 cs[NK*64], sn[NK*64], mu[nf], sd[nf];
float32 W1[nf*H], b1[H], W2[H*C], b2[C].
Settings (class weight, H) are chosen on the tuning split (last 20% of train.in, file order), then the final
model is trained on all of train."""
import json, math, struct, sys

import numpy as np

SEED, D, NK = 1, 64, 12
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 60
MAGIC = 0x31534641
CONFIGS = [(1.0, 16), (3.0, 16), (6.0, 16), (3.0, 32), (6.0, 32)]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def to_float(B):
    return B.astype(np.float64) * 8.0 / 255.0 - 4.0


def tables():
    k = np.arange(NK)[:, None]
    n = np.arange(D)[None, :]
    return np.cos(2 * np.pi * k * n / D), np.sin(2 * np.pi * k * n / D)


def features(X, cs, sn):
    n = X.shape[0]
    d1 = X[:, 1:] - X[:, :-1]
    d2 = d1[:, 1:] - d1[:, :-1]
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(X, axis=1)], axis=1)
    idx = np.arange(D)
    lo = np.maximum(0, idx - 2)
    hi = np.minimum(D, idx + 3)
    ma = (c[:, hi] - c[:, lo]) / (hi - lo)
    r = X - ma
    xc = X - X.mean(1, keepdims=True)
    mag = np.sqrt((xc @ cs.T) ** 2 + (xc @ sn.T) ** 2) / D
    ratio = mag[:, 6:].sum(1) / (mag[:, :6].sum(1) + 1e-9)
    F = np.stack([
        X.mean(1), X.std(1), X.min(1), X.max(1), X.max(1) - X.min(1),
        np.abs(d1).max(1), np.abs(d1).mean(1), d1.std(1), np.abs(d2).max(1),
        (np.abs(d1) > 3.0).sum(1).astype(np.float64),
        (np.abs(d2) > 3.0).sum(1).astype(np.float64),
        np.abs(r).max(1), np.abs(r).mean(1), r.std(1),
        (np.abs(r) > 3.0).sum(1).astype(np.float64),
    ], axis=1)
    return np.concatenate([F, mag, ratio[:, None]], axis=1)


def train_mlp(F, y, cw, H):
    nf = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (nf, H)) * math.sqrt(6.0 / nf)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, 2)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(2, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    w = np.where(y == 1, cw, 1.0)
    w = w / w.sum()
    t = 0
    W1d, W2d = W1.astype(np.float64), W2.astype(np.float64)
    for _ in range(EPOCHS):
        order = rng.permutation(len(y))
        for s in range(0, len(y), BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], w[idx]
            a = z @ W1d + b1.astype(np.float64)
            h = np.maximum(a, 0)
            S = h @ W2d + b2.astype(np.float64)
            S = S - S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = P * ww[:, None]
            gh = (g @ W2d.T) * (a > 0)
            grads = [(z.T @ gh).astype(np.float32) + L2 * W1,
                     gh.sum(0).astype(np.float32),
                     (h.T @ g).astype(np.float32) + L2 * W2,
                     g.sum(0).astype(np.float32)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            W1d, W2d = W1.astype(np.float64), W2.astype(np.float64)
    return params, mu, sd


def predict(params, mu, sd, F):
    W1, b1, W2, b2 = params
    h = np.maximum((F - mu) / sd @ W1.astype(np.float64) + b1, 0)
    return (h @ W2.astype(np.float64) + b2).argmax(1)


def main():
    card = json.load(open(sys.argv[1]))
    B = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = to_float(B)
    cs, sn = tables()
    F = features(X, cs, sn)
    tn = int(0.8 * len(y))  # tuning split: last 20% of train.in, file order
    best, best_acc = None, -1.0
    for cw, H in CONFIGS:
        params, mu, sd = train_mlp(F[:tn], y[:tn], cw, H)
        acc = float((predict(params, mu, sd, F[tn:]) == y[tn:]).mean())
        if acc > best_acc:
            best, best_acc = (cw, H), acc
    cw, H = best
    params, mu, sd = train_mlp(F, y, cw, H)  # final: all of train
    W1, b1, W2, b2 = params
    nf = F.shape[1]
    out = struct.pack("<5i", MAGIC, nf, H, 2, NK)
    out += cs.astype("<f8").tobytes() + sn.astype("<f8").tobytes()
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-spec: ./infer weights.bin in.rec N
 * Reads cos/sin/z-score tables and MLP weights from weights.bin, recomputes the same features in C,
 * forward pass, argmax (first max wins). Output: one byte per record, the class index. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static void features(const unsigned char *b, const double *cs, const double *sn,
                     const int nf, const int NK, double *F) {
    double x[D];
    for (int i = 0; i < D; i++) x[i] = b[i] * 8.0 / 255.0 - 4.0;
    double mean = 0.0; for (int i = 0; i < D; i++) mean += x[i]; mean /= D;
    double var = 0.0; for (int i = 0; i < D; i++) var += (x[i] - mean) * (x[i] - mean);
    double sd = sqrt(var / D);
    double mn = x[0], mx = x[0];
    for (int i = 1; i < D; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    double d1[D - 1], d2[D - 2];
    for (int i = 0; i < D - 1; i++) d1[i] = x[i + 1] - x[i];
    for (int i = 0; i < D - 2; i++) d2[i] = d1[i + 1] - d1[i];
    double m1 = 0.0, s1 = 0.0, v1 = 0.0, a1 = 0.0, maxa1 = 0.0;
    for (int i = 0; i < D - 1; i++) {
        m1 += d1[i]; a1 += fabs(d1[i]); v1 += d1[i] * d1[i];
        if (fabs(d1[i]) > maxa1) maxa1 = fabs(d1[i]);
    }
    m1 /= (D - 1);
    double sd1 = sqrt((v1 - m1 * m1 * (D - 1)) / (D - 1));
    double maxa2 = 0.0; long c2 = 0;
    for (int i = 0; i < D - 2; i++) {
        if (fabs(d2[i]) > maxa2) maxa2 = fabs(d2[i]);
        if (fabs(d2[i]) > 3.0) c2++;
    }
    long c1 = 0;
    for (int i = 0; i < D - 1; i++) if (fabs(d1[i]) > 3.0) c1++;
    double r[D];
    double sr = 0.0, vr = 0.0, maxr = 0.0; long cr = 0;
    for (int i = 0; i < D; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 3 > D ? D : i + 3;
        double m = 0.0; for (int j = lo; j < hi; j++) m += x[j];
        r[i] = x[i] - m / (hi - lo);
        sr += r[i];
        if (fabs(r[i]) > maxr) maxr = fabs(r[i]);
    }
    double mr = sr / D;
    for (int i = 0; i < D; i++) {
        vr += (r[i] - mr) * (r[i] - mr);
        if (fabs(r[i]) > 3.0) cr++;
    }
    double sdr = sqrt(vr / D);
    double mag[12 /*<=NK*/];
    double hib = 0.0, lob = 0.0;
    for (int k = 0; k < NK; k++) {
        double p = 0.0, q = 0.0;
        for (int n = 0; n < D; n++) {
            double xc = x[n] - mean;
            p += xc * cs[(long)k * D + n];
            q += xc * sn[(long)k * D + n];
        }
        mag[k] = sqrt(p * p + q * q) / D;
        if (k < 6) lob += mag[k]; else hib += mag[k];
    }
    int f = 0;
    F[f++] = mean; F[f++] = sd; F[f++] = mn; F[f++] = mx; F[f++] = mx - mn;
    F[f++] = maxa1; F[f++] = a1 / (D - 1); F[f++] = sd1; F[f++] = maxa2;
    F[f++] = (double)c1; F[f++] = (double)c2;
    F[f++] = maxr; F[f++] = sr / D; F[f++] = sdr; F[f++] = (double)cr;
    for (int k = 0; k < NK; k++) F[f++] = mag[k];
    F[f++] = hib / (lob + 1e-9);
    (void)nf;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf, H, C, NK;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&H, wb + 8, 4);
    memcpy(&C, wb + 12, 4); memcpy(&NK, wb + 16, 4);
    if (magic != 0x31534641 || nf < 1 || nf > 4096 || H < 1 || H > 4096 ||
        C < 1 || C > 256 || NK < 1 || NK > 64) { fprintf(stderr, "bad weights\n"); return 3; }
    long tbl = 8L * (2L * NK * D + 2L * nf);
    long mlp = 4L * ((long)nf * H + H + (long)H * C + C);
    if (nw != 20 + tbl + mlp) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *cs = (const double *)(wb + 20);
    const double *sn = cs + (long)NK * D;
    const double *mu = sn + (long)NK * D;
    const double *sd = mu + nf;
    const float *W1 = (const float *)(wb + 20 + tbl);
    const float *b1 = W1 + (long)nf * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *F = malloc(sizeof(double) * nf);
    double *z = malloc(sizeof(double) * nf);
    double *hbuf = malloc(sizeof(double) * H);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, cs, sn, nf, NK, F);
        for (int j = 0; j < nf; j++) z[j] = (F[j] - mu[j]) / sd[j];
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < nf; j++) a += W1[(long)j * H + u] * z[j];
            hbuf[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double v = b2[c];
            for (int u = 0; u < H; u++) v += hbuf[u] * W2[(long)u * C + c];
            s[c] = v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```