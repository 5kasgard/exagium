```hypothesis
Family: label-anostat — a small MLP over 19 interpretable, deterministic per-window statistics computed from the 64 bytes (mean, std, linear-trend slope, residual std, top-2 residual z-scores, half-vs-half mean shift, lag-1 autocorrelation of residuals, log DFT power at 8 frequencies, max first-half/second-half DFT ratio, max |first difference|, count beyond 3 sd).
Why: the three injected anomaly types (single spike, level shift, frequency change) are each directly captured by a couple of these features, so a tiny classifier on them should beat the raw-byte linear/MLP table models that must learn the equivalents from 64×256 lookups. Cost per item should be far below any table model (O(d) arithmetic, ~1k–2k instructions).
Evidence it fails: dev accuracy ≤ label-linear's, or instructions/item not below ~5k.
```
```python
"""label-anostat: 19 hand-crafted anomaly statistics + small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights: int32 magic 0x414E4631, F, H, C; float64 mu[F], sd[F]; float32 W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys
import numpy as np

SEED, H, LR, L2, BATCH, EPOCHS = 1, 16, 1e-2, 1e-4, 64, 300
D, NF, PI = 64, 8, math.pi
T = np.arange(D, dtype=np.float64) - (D - 1) / 2.0
TSUM = float((T * T).sum())


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dft_mag(r, lo, hi, k):
    ang = 2.0 * PI * k * np.arange(lo, hi, dtype=np.float64) / D
    c = float((r[lo:hi] * np.cos(ang)).sum())
    s = float((r[lo:hi] * np.sin(ang)).sum())
    return math.sqrt(c * c + s * s) / (hi - lo) * (D / (hi - lo)) / D * (hi - lo) / D


def features(v):
    """v: (n,64) float64 raw values -> (n,19) float64 features (mirrors infer.c)."""
    n = v.shape[0]
    mean = v.mean(axis=1)
    vc = v - mean[:, None]
    slope = (vc * T).sum(axis=1) / TSUM
    r = vc - slope[:, None] * T
    sd_r = r.std(axis=1) + 1e-12
    ar = np.abs(r)
    maxr = ar.max(axis=1)
    second = np.partition(ar, -2, axis=1)[:, -2]
    shift = (v[:, 32:].mean(axis=1) - v[:, :32].mean(axis=1)) / sd_r
    lag1 = (r[:, :-1] * r[:, 1:]).sum(axis=1) / ((r * r).sum(axis=1) + 1e-12)
    idx = np.arange(D, dtype=np.float64)
    lpow = np.empty((n, NF))
    for k in range(1, NF + 1):
        ang = 2.0 * PI * k * idx / D
        c = (r * np.cos(ang)).sum(axis=1) / D
        s = (r * np.sin(ang)).sum(axis=1) / D
        A = np.sqrt(c * c + s * s)
        lpow[:, k - 1] = np.log((A + 1e-6) / sd_r)
    ratio = np.full(n, -1e9)
    for k in range(1, 5):
        ang = 2.0 * PI * k * idx / D
        c1 = (r[:, :32] * np.cos(ang[:32])).sum(axis=1) / 32.0
        s1 = (r[:, :32] * np.sin(ang[:32])).sum(axis=1) / 32.0
        c2 = (r[:, 32:] * np.cos(ang[32:])).sum(axis=1) / 32.0
        s2 = (r[:, 32:] * np.sin(ang[32:])).sum(axis=1) / 32.0
        A1 = np.sqrt(c1 * c1 + s1 * s1)
        A2 = np.sqrt(c2 * c2 + s2 * s2)
        ratio = np.maximum(ratio, np.log((A2 + 1e-6) / (A1 + 1e-6)))
    maxdiff = np.abs(np.diff(v, axis=1)).max(axis=1)
    count3 = (ar > 3.0 * sd_r).sum(axis=1).astype(np.float64)
    return np.column_stack([mean, v.std(axis=1), slope, sd_r, maxr / sd_r, second / sd_r,
                            shift, lag1, lpow, ratio, maxdiff, count3])


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    d = card["input"]["bytes"]
    assert d == D
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = features(v)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    n = len(y)
    w_class = np.where(y == 1, (n - y.sum()) / max(1.0, float(y.sum())), 1.0)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F.shape[1], H)) * math.sqrt(6.0 / F.shape[1]))
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H))
    b2 = np.zeros(C)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in (W1, b1, W2, b2)]
    params = [W1, b1, W2, b2]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], w_class[idx]
            a = z @ W1 + b1
            hact = np.maximum(a, 0.0)
            S = hact @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= ww[:, None] / ww.sum()
            g2 = P
            gh = (g2 @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(axis=0), hact.T @ g2 + L2 * W2, g2.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, vv = state[i]
                m *= 0.9; m += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x414E4631, F.shape[1], H, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anostat: ./infer weights.bin in.rec N
 * 19 anomaly statistics per 64-byte window + small ReLU MLP. Output record: one byte, argmax class.
 * Weights: magic 0x414E4631, int32 F,H,C; double mu[F], sd[F]; float W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 8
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
    uint32_t k = buf[*pos] | buf[*pos+1] << 8 | buf[*pos+2] << 16 | (uint32_t)buf[*pos+3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double T[D], cosT[NF + 1][D], sinT[NF + 1][D];

static void feat19(const unsigned char *xb, double *f) {
    double v[D], r[D], mean = 0, vstd = 0, slope, sdr, ar[D], maxr = 0, second = 0, shift, lag1n = 0, lag1d = 0;
    double c[NF], s[NF], c1, s1, c2, s2, ratio = -1e9, maxdiff = 0, cnt3 = 0, ts = 0;
    int i, k;
    for (i = 0; i < D; i++) { v[i] = xb[i] / 255.0 * 8.0 - 4.0; mean += v[i]; }
    mean /= D;
    for (i = 0; i < D; i++) { v[i] -= mean; vstd += v[i] * v[i]; }
    vstd = sqrt(vstd / D);
    slope = 0.0;
    for (i = 0; i < D; i++) slope += v[i] * T[i];
    slope /= ts;
    for (i = 0; i < D; i++) { r[i] = v[i] - slope * T[i]; ar[i] = fabs(r[i]); if (ar[i] > maxr) maxr = ar[i]; }
    second = -1.0;
    for (i = 0; i < D; i++) if (ar[i] > second && ar[i] < maxr) second = ar[i];
    if (second < 0) second = maxr;
    { double m1 = 0, m2 = 0, ss = 0; for (i = 0; i < 32; i++) { m1 += v[i]; m2 += v[i + 32]; }
      for (i = 0; i < D; i++) ss += r[i] * r[i];
      sdr = sqrt(ss / D) + 1e-12;
      shift = (m2 - m1) / 32.0 / sdr;
      for (i = 0; i < D - 1; i++) { lag1n += r[i] * r[i + 1]; }
      lag1 = lag1n / (ss + 1e-12);
      for (k = 1; k <= NF; k++) { c[k-1] = s[k-1] = 0.0;
        for (i = 0; i < D; i++) { c[k-1] += r[i] * cosT[k][i]; s[k-1] += r[i] * sinT[k][i]; }
        c[k-1] /= D; s[k-1] /= D; }
      for (k = 1; k <= 4; k++) {
        c1 = s1 = c2 = s2 = 0.0;
        for (i = 0; i < 32; i++) { c1 += r[i] * cosT[k][i]; s1 += r[i] * sinT[k][i];
                                   c2 += r[i + 32] * cosT[k][i + 32]; s2 += r[i + 32] * sinT[k][i + 32]; }
        c1 /= 32; s1 /= 32; c2 /= 32; s2 /= 32;
        double A1 = sqrt(c1 * c1 + s1 * s1), A2 = sqrt(c2 * c2 + s2 * s2);
        double rr = log((A2 + 1e-6) / (A1 + 1e-6));
        if (rr > ratio) ratio = rr; }
      for (i = 0; i < D - 1; i++) { double dd = fabs(v[i + 1] - v[i]); if (dd > maxdiff) maxdiff = dd; }
      for (i = 0; i < D; i++) if (ar[i] > 3.0 * sdr) cnt3 += 1.0; }
    f[0] = mean; f[1] = vstd; f[2] = slope; f[3] = sdr;
    f[4] = maxr / sdr; f[5] = second / sdr; f[6] = shift; f[7] = lag1;
    for (k = 0; k < NF; k++) f[8 + k] = log((sqrt(c[k]*c[k] + s[k]*s[k]) + 1e-6) / sdr);
    f[16] = ratio; f[17] = maxdiff; f[18] = cnt3;
    (void)second;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || (wb[0] | wb[1]<<8 | wb[2]<<16 | (uint32_t)wb[3]<<24) != 0x414E4631u) {
        fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F, H, C;
    memcpy(&F, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (F != 19 || H < 1 || C != 2 || nw != 16L + 8L * (2 * F) + 4L * ((long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16), *sd = mu + F;
    const float *W1 = (const float *)(sd + F), *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    for (int i = 0; i < D; i++) T[i] = i - (D - 1) / 2.0;
    double ts = 0;
    for (int i = 0; i < D; i++) ts += T[i] * T[i];
    for (int k = 0; k <= NF; k++)
        for (int i = 0; i < D; i++) {
            double a = 2.0 * PI * k * i / D;
            cosT[k][i] = cos(a); sinT[k][i] = sin(a);
        }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[19], acc[H];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        feat19(xi, f);
        double s[C];
        for (int cc = 0; cc < C; cc++) s[cc] = b2[cc];
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            for (int j = 0; j < F; j++) a += ((f[j] - mu[j]) / sd[j]) * W1[(long)j * H + h];
            acc[h] = a > 0.0 ? a : 0.0;
        }
        for (int h = 0; h < H; h++)
            for (int cc = 0; cc < C; cc++) s[cc] += acc[h] * W2[(long)h * C + cc];
        best = 0;
        for (int cc = 1; cc < C; cc++) if (s[cc] > s[best]) best = (unsigned char)cc;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```