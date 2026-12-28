```hypothesis
Family "stat-quad": a fixed 20-dimensional statistical feature extractor (fit residuals, cusum drift, half-window
asymmetries, sliding-mean excursion, skew, autocorrelation) computed from the 64 decoded samples, feeding a small
ReLU MLP (H=16) trained with Adam on class-balanced cross-entropy. The three anomaly types (spike, level shift,
frequency change) are each directly visible in a couple of these features, so a linear/1-hidden-layer head on them
should approach the ~0.986 best while costing only ~20*16 + 16*2 multiply-adds per item (≈ a few thousand
instructions), far below feat-mlp's 494k. If dev accuracy lands near the 0.905 majority floor or well below
label-linear, the feature set is not capturing the injections and the family fails.
```

```python
"""stat-quad: 20 hand-crafted anomaly statistics per 64-sample window + small ReLU MLP (H=16).
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, deterministic, single process)
Signal decoded as byte/255*8-4. Features standardized on train; standardization folded into first-layer weights.
Weights: int32 magic 0x41515331, F, H, C; float32 W1[F*H], b1[H], W2[H*C], b2[C]."""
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


def feats(s):
    t = np.arange(64.0)
    m = s.mean()
    sd = s.std()
    d = np.diff(s)
    d2 = np.diff(s, n=2)
    den = ((t - 31.5) ** 2).sum()
    b = ((t - 31.5) * (s - m)).sum() / den
    a = m - b * 31.5
    r = s - (a + b * t)
    ss = np.sort(s)
    med = 0.5 * (ss[31] + ss[32])
    cs = np.cumsum(s - m)
    u = cs - (np.arange(1, 65) / 64.0) * cs[-1]
    d1, dh = d[:31], d[31:]
    e1, eh = d2[:31], d2[31:]
    h1, h2 = s[:32], s[32:]
    slide = np.convolve(s, np.ones(8) / 8.0, "valid")
    sdp = sd if sd > 1e-12 else 1.0
    return [
        m, sd, s.min(), s.max(),
        np.abs(d).mean(), np.abs(d).max(), np.abs(d2).max(),
        r.std(), np.abs(r).max(), np.abs(s - med).max(),
        np.abs(u).max() / sdp,
        abs(h2.mean() - h1.mean()) / sdp,
        abs(np.log((dh.std() if dh.std() > 1e-12 else 1e-12) / (d1.std() if d1.std() > 1e-12 else 1e-12))),
        float((np.abs(s - m) > 2.5 * sd).sum()),
        np.abs(slide - m).max() / sdp,
        ((s[:-1] - m) * (s[1:] - m)).sum() / max(((s - m) ** 2).sum(), 1e-12),
        np.abs(dh).max() - np.abs(d1).max(),
        ((s - m) ** 3).mean() / (sd ** 3 + 1e-12),
        np.abs(eh).max() - np.abs(e1).max(),
        (s.max() - s.min()) / sdp,
    ]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    S = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = np.stack([feats(S[i]) for i in range(len(S))])
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-12] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (len(mu), H)) * math.sqrt(6.0 / len(mu))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    cw = np.ones(C, np.float64)
    for c in range(C):
        nc = (y == c).sum()
        cw[c] = n / (C * max(nc, 1))
    w = cw[y].astype(np.float32)
    w /= w.mean()
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            z, yy, ww = Z[idx], y[idx], w[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            Sg = h @ W2 + b2
            Sg -= Sg.max(axis=1, keepdims=True)
            P = np.exp(Sg)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= ww[:, None]
            P /= ww.sum()
            g = P.astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    # fold standardization into layer 1
    W1r = (W1 / sd[:, None]).astype(np.float32)
    b1r = (b1 - (mu / sd) @ W1).astype(np.float32)
    out = struct.pack("<4i", 0x41515331, len(mu), H, C)
    out += W1r.astype("<f4").tobytes() + b1r.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* stat-quad infer: ./infer weights.bin in.rec N
 * 20 statistical features per 64-byte window (double precision, mirroring train.py), then ReLU MLP.
 * Weights: int32 magic 0x41515331, F, H, C; float32 W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 20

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *xb, double *f) {
    double s[D];
    for (int i = 0; i < D; i++) s[i] = xb[i] / 255.0 * 8.0 - 4.0;
    double m = 0; for (int i = 0; i < D; i++) m += s[i]; m /= D;
    double v = 0; for (int i = 0; i < D; i++) v += (s[i] - m) * (s[i] - m);
    double sd = sqrt(v / D);
    double mn = s[0], mx = s[0];
    for (int i = 1; i < D; i++) { if (s[i] < mn) mn = s[i]; if (s[i] > mx) mx = s[i]; }
    double adm = 0, mad = 0, mad2 = 0;
    double d[D - 1], e[D - 2];
    for (int i = 0; i < D - 1; i++) { d[i] = s[i + 1] - s[i]; adm += fabs(d[i]); if (fabs(d[i]) > mad) mad = fabs(d[i]); }
    adm /= (D - 1);
    for (int i = 0; i < D - 2; i++) { e[i] = s[i + 2] - 2 * s[i + 1] + s[i]; if (fabs(e[i]) > mad2) mad2 = fabs(e[i]); }
    double num = 0, den = 0;
    for (int i = 0; i < D; i++) { num += (i - 31.5) * (s[i] - m); den += (i - 31.5) * (i - 31.5); }
    double b = num / den, a = m - b * 31.5;
    double rs = 0, mar = 0;
    for (int i = 0; i < D; i++) {
        double r = s[i] - (a + b * i);
        rs += r * r; if (fabs(r) > mar) mar = fabs(r);
    }
    double rsd = sqrt(rs / D);
    double ss[D]; memcpy(ss, s, sizeof ss); qsort(ss, D, sizeof(double), cmpd);
    double med = 0.5 * (ss[31] + ss[32]);
    double mmed = 0;
    for (int i = 0; i < D; i++) if (fabs(s[i] - med) > mmed) mmed = fabs(s[i] - med);
    double cs = 0, mcu = 0;
    for (int i = 0; i < D; i++) {
        cs += s[i] - m;
        double u = fabs(cs - (i + 1) / 64.0 * cs);
        if (u > mcu) mcu = u;
    }
    double h1m = 0, h2m = 0;
    for (int i = 0; i < 32; i++) { h1m += s[i]; h2m += s[i + 32]; }
    h1m /= 32; h2m /= 32;
    double d1s = 0, dhs = 0, d1m = 0, dhm = 0, e1m = 0, ehm = 0;
    for (int i = 0; i < 31; i++) { d1s += d[i] * d[i]; if (fabs(d[i]) > d1m) d1m = fabs(d[i]); if (fabs(e[i]) > e1m) e1m = fabs(e[i]); }
    for (int i = 31; i < D - 1; i++) { dhs += d[i] * d[i]; if (fabs(d[i]) > dhm) dhm = fabs(d[i]); }
    for (int i = 31; i < D - 2; i++) if (fabs(e[i]) > ehm) ehm = fabs(e[i]);
    d1s = sqrt(d1s / 31); dhs = sqrt(dhs / 32);
    if (d1s < 1e-12) d1s = 1e-12;
    if (dhs < 1e-12) dhs = 1e-12;
    int cnt = 0; double thr = 2.5 * sd;
    for (int i = 0; i < D; i++) if (fabs(s[i] - m) > thr) cnt++;
    double ms8 = 0;
    for (int i = 0; i <= D - 8; i++) {
        double sm = 0; for (int j = 0; j < 8; j++) sm += s[i + j];
        sm /= 8; if (fabs(sm - m) > ms8) ms8 = fabs(sm - m);
    }
    double cov = 0;
    for (int i = 0; i < D - 1; i++) cov += (s[i] - m) * (s[i + 1] - m);
    double ac = cov / (v > 1e-12 ? v : 1e-12);
    double sk = 0;
    for (int i = 0; i < D; i++) sk += (s[i] - m) * (s[i] - m) * (s[i] - m);
    sk = sk / D / (sd * sd * sd + 1e-12);
    double sdp = sd > 1e-12 ? sd : 1.0;
    f[0] = m; f[1] = sd; f[2] = mn; f[3] = mx;
    f[4] = adm; f[5] = mad; f[6] = mad2;
    f[7] = rsd; f[8] = mar; f[9] = mmed;
    f[10] = mcu / sdp;
    f[11] = fabs(h2m - h1m) / sdp;
    f[12] = fabs(log(dhs / d1s));
    f[13] = (double)cnt;
    f[14] = ms8 / sdp;
    f[15] = ac;
    f[16] = dhm - d1m;
    f[17] = sk;
    f[18] = ehm - e1m;
    f[19] = (mx - mn) / sdp;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41515331) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != NF || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W1 = (const float *)(hd + 4), *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H), *sc = malloc(sizeof(float) * C);
    double f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < NF; j++) a += (float)f[j] * W1[(long)j * H + u];
            h[u] = a > 0.0f ? (float)a : 0.0f;
        }
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            if (hu != 0.0f) for (int c = 0; c < C; c++) sc[c] += hu * W2[(long)u * C + c];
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