```hypothesis
Family: anfeat-mlp — a compact feature-engineering model. The three injected anomaly types have direct,
cheap statistical signatures in a 64-sample window: spikes show up as extreme robust residuals
(|x - median| / MAD), level shifts as an outlier in the best split-point z-score of mean differences,
and frequency changes as redistributed DFT energy across k=1..10. I compute 30 such features per window
(robust spike stats, best-split shift z, chunk-mean spread, DFT amplitudes A1..A10, high/low band energy
ratio, A2/A1, A3/A1, lag-1/lag-4 correlation, diff stats, skew), standardize them, and train a 16-unit
ReLU MLP (Adam, fixed seed, deterministic) in Python; infer.c recomputes the same features in doubles and
runs the ~500-float network. This should beat label-linear (0.9595) because the class boundary in raw
byte space is highly nonlinear in time, but nearly linear in these features; expected ~0.98 at a few
thousand instructions/item (cheaper than feat-mlp's 10088). Failure evidence: dev accuracy below ~0.96,
i.e. the features miss one anomaly type (most likely the frequency change).
```

```python
"""anfeat-mlp: 30 handcrafted anomaly features + 16-unit ReLU MLP for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Weights format: int32 magic 0x32464541, int32 nf, int32 H, int32 C;
float32 mu[nf], isd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

NF, H = 30, 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 150
MAGIC = 0x32464541  # "AEF2"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def lagc(x, l):
    a, b = x[:, :-l], x[:, l:]
    a0 = a - a.mean(1, keepdims=True)
    b0 = b - b.mean(1, keepdims=True)
    num = (a0 * b0).sum(1)
    den = np.sqrt((a0 ** 2).sum(1) * (b0 ** 2).sum(1)) + 1e-12
    return num / den


def feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    F = np.empty((n, NF), np.float64)
    mu = x.mean(1)
    sd = x.std(1) + 1e-9
    med = np.median(x, 1)
    r = x - med[:, None]
    ar = np.abs(r)
    rsd = 1.4826 * np.median(ar, 1) + 1e-9
    srt = np.sort(ar, 1)
    F[:, 0] = mu
    F[:, 1] = x.std(1)
    F[:, 2] = srt[:, -1]
    F[:, 3] = srt[:, -1] / rsd
    F[:, 4] = srt[:, -4:].mean(1)
    F[:, 5] = r.max(1)
    F[:, 6] = -r.min(1)
    csum = np.cumsum(x, 1)
    tot = csum[:, -1]
    best = np.zeros(n)
    for s in range(4, 61):
        ml = csum[:, s - 1] / s
        mr = (tot - csum[:, s - 1]) / (64 - s)
        z = np.abs(ml - mr) / (rsd * math.sqrt(1.0 / s + 1.0 / (64 - s)) + 1e-12)
        np.maximum(best, z, out=best)
    F[:, 7] = best
    ch = x.reshape(n, 4, 16).mean(2)
    F[:, 8] = ch.std(1) / (rsd + 1e-12)
    t = np.arange(64)
    for k in range(1, 11):
        ang = 2 * math.pi * k * t / 64
        F[:, 8 + k] = 2 * np.hypot((x * np.cos(ang)).sum(1), (x * np.sin(ang)).sum(1)) / 64
    el = F[:, 9] ** 2 + F[:, 10] ** 2 + F[:, 11] ** 2
    eh = sum(F[:, 12 + i] ** 2 for i in range(7))
    F[:, 19] = eh / (el + 1e-12)
    F[:, 20] = F[:, 10] / (F[:, 9] + 1e-12)
    F[:, 21] = F[:, 11] / (F[:, 9] + 1e-12)
    F[:, 22] = lagc(x, 1)
    F[:, 23] = lagc(x, 4)
    d = x[:, 1:] - x[:, :-1]
    F[:, 24] = np.abs(d).max(1) / rsd
    F[:, 25] = np.abs(d).mean(1)
    sg = np.sign(d)
    F[:, 26] = (sg[:, 1:] * sg[:, :-1] < 0).sum(1) / 62.0
    F[:, 27] = (np.abs(x - mu[:, None]) > 3 * sd[:, None]).sum(1) / 64.0
    F[:, 28] = ((x - mu[:, None]) ** 3).mean(1) / (sd[:, None] ** 3 + 1e-12)
    F[:, 29] = srt[:, -2] / rsd
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n, k = Z.shape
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
    out = struct.pack("<4i", MAGIC, NF, H, C)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anfeat-mlp: ./infer weights.bin in.rec N
 * Recomputes the 30 anomaly features per 64-byte window (must match train.py's feats()),
 * standardizes, runs a ReLU MLP, outputs the argmax class byte (first max wins). */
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

/* features: must match feats() in train.py exactly */
static void features(const unsigned char *b, double *f) {
    double x[64], v[64], csum[64], run = 0.0;
    for (int t = 0; t < 64; t++) {
        x[t] = b[t] * (8.0 / 255.0) - 4.0;
        run += x[t]; csum[t] = run;
    }
    double mu = run / 64.0, var = 0.0, m3 = 0.0;
    for (int t = 0; t < 64; t++) { double dx = x[t] - mu; var += dx * dx; m3 += dx * dx * dx; }
    var /= 64.0; m3 /= 64.0;
    double sd = sqrt(var) + 1e-9;
    memcpy(v, x, sizeof v); qsort(v, 64, sizeof(double), cmpd);
    double med = 0.5 * (v[31] + v[32]);
    for (int t = 0; t < 64; t++) v[t] = fabs(x[t] - med);
    qsort(v, 64, sizeof(double), cmpd);
    double mad = 0.5 * (v[31] + v[32]);
    double rsd = 1.4826 * mad + 1e-9;
    double amax = v[63];
    f[0] = mu; f[1] = sqrt(var);
    f[2] = amax; f[3] = amax / rsd;
    f[4] = (v[60] + v[61] + v[62] + v[63]) / 4.0;
    double rmax = -1e30, rmin = 1e30;
    for (int t = 0; t < 64; t++) {
        double r = x[t] - med;
        if (r > rmax) rmax = r;
        if (r < rmin) rmin = r;
    }
    f[5] = rmax; f[6] = -rmin;
    double tot = csum[63], best = 0.0;
    for (int s = 4; s < 61; s++) {
        double ml = csum[s - 1] / s, mr = (tot - csum[s - 1]) / (64 - s);
        double z = fabs(ml - mr) / (rsd * sqrt(1.0 / s + 1.0 / (64.0 - s)) + 1e-12);
        if (z > best) best = z;
    }
    f[7] = best;
    double chm[4], cm = 0.0;
    for (int c = 0; c < 4; c++) {
        double s2 = 0.0;
        for (int t = 16 * c; t < 16 * c + 16; t++) s2 += x[t];
        chm[c] = s2 / 16.0; cm += chm[c];
    }
    cm /= 4.0;
    double cv = 0.0;
    for (int c = 0; c < 4; c++) cv += (chm[c] - cm) * (chm[c] - cm);
    cv /= 4.0;
    f[8] = sqrt(cv) / (rsd + 1e-12);
    double A[11];
    for (int k = 1; k <= 10; k++) {
        double a = 0.0, bb = 0.0;
        for (int t = 0; t < 64; t++) {
            double ang = 2.0 * M_PI * k * t / 64.0;
            a += x[t] * cos(ang); bb += x[t] * sin(ang);
        }
        A[k] = 2.0 * hypot(a, bb) / 64.0;
        f[8 + k] = A[k];
    }
    double el = A[1] * A[1] + A[2] * A[2] + A[3] * A[3], eh = 0.0;
    for (int k = 4; k <= 10; k++) eh += A[k] * A[k];
    f[19] = eh / (el + 1e-12);
    f[20] = A[2] / (A[1] + 1e-12);
    f[21] = A[3] / (A[1] + 1e-12);
    for (int l = 1, li = 0; l <= 4; l += 3, li++) { /* l = 1 then 4 */
        double am = 0.0, bm = 0.0;
        int m = 64 - l;
        for (int t = 0; t < m; t++) { am += x[t]; bm += x[t + l]; }
        am /= m; bm /= m;
        double num = 0.0, da = 0.0, db = 0.0;
        for (int t = 0; t < m; t++) {
            double a0 = x[t] - am, b0 = x[t + l] - bm;
            num += a0 * b0; da += a0 * a0; db += b0 * b0;
        }
        f[22 + li] = num / (sqrt(da * db) + 1e-12);
    }
    double maxad = 0.0, sumad = 0.0;
    int ch_cnt = 0, cnt3 = 0;
    double prevsg = 0.0;
    for (int t = 0; t < 63; t++) {
        double dt = x[t + 1] - x[t], ad = fabs(dt);
        if (ad > maxad) maxad = ad;
        sumad += ad;
        double sgx = dt > 0 ? 1.0 : dt < 0 ? -1.0 : 0.0;
        if (t > 0 && sgx * prevsg < 0) ch_cnt++;
        prevsg = sgx;
    }
    f[24] = maxad / rsd;
    f[25] = sumad / 63.0;
    f[26] = ch_cnt / 62.0;
    for (int t = 0; t < 64; t++) if (fabs(x[t] - mu) > 3.0 * sd) cnt3++;
    f[27] = cnt3 / 64.0;
    f[28] = m3 / (sd * sd * sd + 1e-12);
    f[29] = v[62] / rsd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x32464541) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], H = hd[2], C = hd[3];
    if (nf < 1 || nf > 4096 || H < 1 || H > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *isd = mu + nf;
    const float *W1 = isd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * nf);
    double *hid = malloc(sizeof(double) * H);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, fv);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < nf; j++)
                a += ((fv[j] - (double)mu[j]) * (double)isd[j]) * (double)W1[(long)j * H + u];
            hid[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double sc = b2[c];
            for (int u = 0; u < H; u++) sc += hid[u] * (double)W2[(long)u * C + c];
            s[c] = (float)sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```