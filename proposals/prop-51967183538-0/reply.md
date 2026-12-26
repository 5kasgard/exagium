```hypothesis
Family: "anofeat2" — deterministic statistical/spectral anomaly features + a small MLP head.
Each 64-byte window is decoded to doubles and summarized by 16 handcrafted features: robust spike score
(median-of-3 filter residual), standardized CUSUM level-shift score (full window and per half), max/mean
first-difference, 20-bin DFT peak (frequency, coherence, off-peak residual energy, single-sinusoid residual std),
first-half vs second-half DFT peak frequency and amplitude ratio (frequency change), and skew/kurtosis moments.
These directly target the three injected anomaly types (spike, level shift, frequency change), so a tiny
8-unit MLP on top should beat pixel-level linear/MLP tables at a fraction of the cost (features cost ~5k
instructions vs 493k for feat-mlp). Trained with Adam, fixed seed, deterministic; features computed with
identical formulas in numpy (float64) and C (double). Failure mode: if dev accuracy falls below label-linear
(~0.96) or C/numpy feature drift flips predictions, the family does not work.
```

```python
"""anofeat2: statistical/spectral anomaly features + small MLP for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (16): sd/2, max|z|, median3 spike score, CUSUM level score, max|diff|, mean|diff|,
DFT peak index (k=1..20), peak coherence, single-sinusoid residual std, off-peak spectral ratio,
half-peak frequency gap, half-peak amplitude log-ratio, skew, kurtosis, half-skew difference, half CUSUM.
Weights: int32 magic 0x31464641, NF, H, C; float32 fmean[NF], finv[NF], W1[NF*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

NF, H, SEED = 16, 8, 1
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = v.shape
    mu = v.mean(1, keepdims=True)
    sd = v.std(1, keepdims=True)
    sd = np.where(sd < 1e-12, 1e-12, sd)
    z = (v - mu) / sd
    f = [sd[:, 0] / 2.0, np.abs(z).max(1)]
    # spike: median-of-3 with clamped edges
    pad = np.concatenate([v[:, :1], v, v[:, -1:]], axis=1)
    w = np.stack([pad[:, :-2], pad[:, 1:-1], pad[:, 2:]], axis=2)
    med = np.median(w, axis=2)
    f.append((np.abs(v - med) / sd).max(1))
    # CUSUM level, full window
    P = np.cumsum(v, axis=1)
    T = P[:, -1:]
    s = np.arange(1, d, dtype=np.float64)
    num = T * s - d * P[:, :-1]
    f.append((np.abs(num / (s * (d - s))) / sd).max(1))
    dif = np.abs(np.diff(v, axis=1))
    f += [dif.max(1) / sd[:, 0], dif.mean(1) / sd[:, 0]]
    # DFT k=1..20
    t = np.arange(d)
    base = np.exp(-2j * np.pi * np.outer(t, np.arange(1, 21)) / d)
    amp = np.abs((v - mu) @ base)
    pk = amp.argmax(1) + 1
    ap = amp[np.arange(n), pk - 1]
    f += [pk.astype(np.float64), ap / (sd[:, 0] * 8.0)]
    off = np.maximum((amp ** 2).sum(1) - ap ** 2, 0.0)
    f.append(np.sqrt(off) / np.maximum(ap, 1e-12))
    # single-sinusoid residual at pk
    cosT = np.cos(2 * np.pi * np.outer(t, np.arange(1, 21)) / d)
    sinT = np.sin(2 * np.pi * np.outer(t, np.arange(1, 21)) / d)
    cg, sg = cosT[:, pk - 1].T, sinT[:, pk - 1].T
    c = 2 * ((v - mu) * cg).sum(1) / d
    sn = 2 * ((v - mu) * sg).sum(1) / d
    res = (v - mu) - c[:, None] * cg - sn[:, None] * sg
    f.append(res.std(1) / sd[:, 0])
    # halves: 32-point DFT peaks
    L, R = v[:, :32], v[:, 32:]
    Lc, Rc = L - L.mean(1, keepdims=True), R - R.mean(1, keepdims=True)
    b32 = np.exp(-2j * np.pi * np.outer(np.arange(32), np.arange(1, 11)) / 32.0)
    aL, aR = np.abs(Lc @ b32), np.abs(Rc @ b32)
    pL, pR = aL.argmax(1) + 1, aR.argmax(1) + 1
    apL, apR = aL[np.arange(n), pL - 1], aR[np.arange(n), pR - 1]
    f += [np.abs(pL - pR).astype(np.float64),
          np.abs(np.log((apL + 1e-9) / (apR + 1e-9)))]
    f += [(z ** 3).mean(1), (z ** 4).mean(1),
          (z[:, 32:] ** 3).mean(1) - (z[:, :32] ** 3).mean(1)]
    # CUSUM level within each half
    hl = np.zeros(n)
    for h in range(2):
        Ph = np.cumsum(v[:, h * 32:(h + 1) * 32], axis=1)
        Th = Ph[:, -1:]
        sh = np.arange(1, 32, dtype=np.float64)
        numh = Th * sh - 32.0 * Ph[:, :-1]
        hl = np.maximum(hl, (np.abs(numh / (sh * (32 - sh))) / sd).max(1))
    f.append(hl)
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    fmean = F.mean(0)
    fsd = F.std(0)
    fsd = np.where(fsd < 1e-12, 1e-12, fsd)
    Z = ((F - fmean) / fsd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            zz, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                Pm = np.exp(S)
                Pm /= Pm.sum(axis=1, keepdims=True)
                Pm[np.arange(len(yy)), yy] -= 1.0
                return (Pm / len(yy)).astype(np.float32)

            a = zz @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [zz.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, vv = state[i]
                m *= 0.9
                m += 0.1 * gr
                vv *= 0.999
                vv += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31464641, NF, H, C)
    out += fmean.astype("<f4").tobytes() + (1.0 / fsd).astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anofeat2 infer: ./infer weights.bin in.rec N
 * Recomputes the 16 anomaly features per 64-byte window (same formulas as train.py, double precision),
 * standardizes, runs an 8-unit ReLU layer, outputs the argmax class byte. Weights: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 16
#define D 64
#define PI 3.14159265358979323846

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

static void features(const unsigned char *xb, double *f) {
    double v[D], z[D], mu = 0, m2 = 0;
    for (int i = 0; i < D; i++) { v[i] = xb[i] * (8.0 / 255.0) - 4.0; mu += v[i]; }
    mu /= D;
    for (int i = 0; i < D; i++) { double t = v[i] - mu; m2 += t * t; }
    double sd = sqrt(m2 / D); if (sd < 1e-12) sd = 1e-12;
    for (int i = 0; i < D; i++) z[i] = (v[i] - mu) / sd;
    f[0] = sd / 2.0;
    double mx = 0;
    for (int i = 0; i < D; i++) { double a = fabs(z[i]); if (a > mx) mx = a; }
    f[1] = mx;
    double sp = 0;
    for (int i = 0; i < D; i++) {
        double a = v[i > 0 ? i - 1 : 0], c = v[i < D - 1 ? i + 1 : D - 1], b = v[i];
        double mn = a < b ? a : b, mxc = a > b ? a : b;
        double med = c < mn ? mn : (c > mxc ? mxc : c);
        double r = fabs(v[i] - med) / sd; if (r > sp) sp = r;
    }
    f[2] = sp;
    double T = 0;
    for (int i = 0; i < D; i++) T += v[i];
    double P = 0, lv = 0;
    for (int s = 1; s < D; s++) {
        P += v[s - 1];
        double val = fabs((T * s - D * P) / ((double)s * (D - s))) / sd;
        if (val > lv) lv = val;
    }
    f[3] = lv;
    double md = 0, mad = 0;
    for (int i = 0; i < D - 1; i++) { double a = fabs(v[i + 1] - v[i]); if (a > md) md = a; mad += a; }
    f[4] = md / sd; f[5] = mad / (D - 1) / sd;
    double amps[20], ap = 0, sp2 = 0; int pk = 1;
    for (int k = 1; k <= 20; k++) {
        double re = 0, im = 0;
        for (int t = 0; t < D; t++) {
            double ph = -2.0 * PI * k * t / D, w = v[t] - mu;
            re += w * cos(ph); im += w * sin(ph);
        }
        double a = sqrt(re * re + im * im);
        amps[k - 1] = a; sp2 += a * a;
        if (a > ap) { ap = a; pk = k; }
    }
    f[6] = (double)pk;
    f[7] = ap / (sd * 8.0);
    sp2 -= ap * ap; if (sp2 < 0) sp2 = 0;
    f[9] = sqrt(sp2) / (ap > 1e-12 ? ap : 1e-12);
    double re = 0, im = 0;
    for (int t = 0; t < D; t++) {
        double ph = 2.0 * PI * pk * t / D, w = v[t] - mu;
        re += w * cos(ph); im += w * sin(ph);
    }
    double c = 2 * re / D, s2 = 2 * im / D, rs = 0;
    for (int t = 0; t < D; t++) {
        double r = (v[t] - mu) - c * cos(2.0 * PI * pk * t / D) - s2 * sin(2.0 * PI * pk * t / D);
        rs += r * r;
    }
    f[8] = sqrt(rs / D) / sd;
    double HL = 0, HR = 0;
    for (int i = 0; i < 32; i++) { HL += v[i]; HR += v[i + 32]; }
    HL /= 32.0; HR /= 32.0;
    int pL = 1, pR = 1; double aL = 0, aR = 0;
    for (int k = 1; k <= 10; k++) {
        double reL = 0, imL = 0, reR = 0, imR = 0;
        for (int t = 0; t < 32; t++) {
            double ph = -2.0 * PI * k * t / 32.0, wl = v[t] - HL, wr = v[t + 32] - HR;
            reL += wl * cos(ph); imL += wl * sin(ph);
            reR += wr * cos(ph); imR += wr * sin(ph);
        }
        double a = sqrt(reL * reL + imL * imL); if (a > aL) { aL = a; pL = k; }
        double b = sqrt(reR * reR + imR * imR); if (b > aR) { aR = b; pR = k; }
    }
    f[10] = (double)(pL > pR ? pL - pR : pR - pL);
    f[11] = fabs(log((aL + 1e-9) / (aR + 1e-9)));
    double m3 = 0, m4 = 0, s3L = 0, s3R = 0;
    for (int i = 0; i < D; i++) { m3 += z[i] * z[i] * z[i]; m4 += z[i] * z[i] * z[i] * z[i]; }
    f[12] = m3 / D; f[13] = m4 / D;
    for (int i = 0; i < 32; i++) {
        s3L += z[i] * z[i] * z[i];
        s3R += z[i + 32] * z[i + 32] * z[i + 32];
    }
    f[14] = s3R / 32.0 - s3L / 32.0;
    double hlv = 0;
    for (int h = 0; h < 2; h++) {
        double Th = 0, Ph = 0;
        for (int i = 0; i < 32; i++) Th += v[h * 32 + i];
        for (int s = 1; s < 32; s++) {
            Ph += v[h * 32 + s - 1];
            double val = fabs((Th * s - 32.0 * Ph) / ((double)s * (32 - s))) / sd;
            if (val > hlv) hlv = val;
        }
    }
    f[15] = hlv;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464641) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], H = hd[2], C = hd[3];
    if (nf != NF || H < 1 || C != 2 ||
        nw != 16 + 4L * (nf + nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fmean = (const float *)(hd + 4), *finv = fmean + nf;
    const float *W1 = finv + nf, *b1 = W1 + (long)nf * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], acc[H];
    float s[C];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < NF; j++) a += (f[j] - (double)fmean[j]) * (double)finv[j] * (double)W1[j * H + u];
            acc[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double v = b2[c];
            for (int u = 0; u < H; u++) v += acc[u] * (double)W2[u * C + c];
            s[c] = (float)v;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```