```hypothesis
Family: label-resfeat — a tiny MLP over 10 hand-crafted shape features computed per window (both in train.py and infer.c, identically): max |v - median|/sd (spike), max residual from a 5-sample moving average, max and RMS of first/second differences, max split-mean difference over t=8..56 (level shift) on both v and its first differences, range/sd, MAD, and lag-1 autocorrelation (frequency change). The three anomaly types map directly onto these statistics, so a 16-unit ReLU head should separate them far better than a linear model on raw bytes (label-linear must learn sinusoid-invariant detectors from scratch), while inference stays O(d) with no per-item matrix work — likely under ~2000 instructions/item, i.e. near the cheap end of the front (beating spec's 7860). If dev accuracy stays at or below label-linear's level (≈ majority+linear plateau ~0.94–0.96), the feature set does not capture the injected anomalies and the family fails.
```

```python
"""label-resfeat: 10 hand-crafted shape features per 64-byte window + small ReLU MLP head.
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, deterministic, single thread)
Features (on decoded v = b/255*8-4): spike, movavg5 residual, d2 max, d1 max, d1 rms,
split-mean level shift (v), range/sd, MAD, split-mean level shift (d1), lag-1 autocorr.
Feature standardization is folded into the first-layer weights; export is pure float32 MLP.
Format: int32 magic 0x41524631, F, H, C; float32 W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, C = 10, 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = v.shape[1]
    m = v.mean(1)
    sd = v.std(1)
    sd = np.where(sd < 1e-12, 1.0, sd)
    med = np.median(v, axis=1)
    f1 = np.abs(v - med[:, None]).max(1) / sd
    idx = np.arange(n)
    lo = np.maximum(idx - 2, 0)
    hi = np.minimum(idx + 3, n)
    cs = np.zeros((v.shape[0], n + 1))
    cs[:, 1:] = np.cumsum(v, axis=1)
    mov = (cs[:, hi] - cs[:, lo]) / (hi - lo)
    f2 = np.abs(v - mov).max(1) / sd
    d1 = v[:, 1:] - v[:, :-1]
    d2 = v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]
    f3 = np.abs(d2).max(1) / sd
    f4 = np.abs(d1).max(1) / sd
    f5 = np.sqrt((d1 ** 2).mean(1)) / sd
    ts = np.arange(8, n - 7)
    tot = cs[:, n]
    pre = cs[:, ts] / ts
    post = (tot[:, None] - cs[:, ts]) / (n - ts)
    f6 = np.abs(pre - post).max(1) / sd
    f7 = (v.max(1) - v.min(1)) / sd
    f8 = np.abs(v - med[:, None]).mean(1) / sd
    d1s = d1.std(1)
    d1s = np.where(d1s < 1e-12, 1.0, d1s)
    cd1 = np.zeros((v.shape[0], n))
    cd1[:, 1:] = np.cumsum(d1, axis=1)
    tot1 = cd1[:, n - 1]
    pre1 = cd1[:, ts] / ts
    post1 = (tot1[:, None] - cd1[:, ts]) / (n - ts)
    f9 = np.abs(pre1 - post1).max(1) / d1s
    f10 = ((v[:, :-1] - m[:, None]) * (v[:, 1:] - m[:, None])).sum(1) / ((n - 1) * sd * sd)
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10], axis=1)


def main():
    json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Xf = features(Xb)
    mu, sg = Xf.mean(0), Xf.std(0)
    sg = np.where(sg < 1e-12, 1.0, sg)
    Z = ((Xf - mu) / sg).astype(np.float32)
    n = Z.shape[0]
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
            S = z @ W1 + b1
            h = np.maximum(S, 0)
            Sc = h @ W2 + b2
            Sc = Sc - Sc.max(axis=1, keepdims=True)
            P = np.exp(Sc)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (S > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mm, vv = state[i]
                mm *= 0.9; mm += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    W1f = (W1 / sg[:, None].astype(np.float32)).astype(np.float32)
    b1f = (b1 - (mu / sg).astype(np.float32) @ W1f).astype(np.float32)
    out = struct.pack("<3i", 0x41524631, F, H, C)
    out += W1f.astype("<f4").tobytes() + b1f.astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat infer: ./infer weights.bin in.rec N
 * Computes the same 10 shape features as train.py (double precision), then a 16-unit ReLU MLP.
 * Weights: int32 magic 0x41524631, F, H, C; float32 W1[F*H], b1[H], W2[H*C], b2[C]. */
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

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41524631) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || F > 64 || H < 1 || H > 256 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W1 = (const float *)(hd + 4), *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[64], med[64], d1[63], d2[62], cs[65], cd1[64];
    double f[64], hacc[256], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double m = 0;
        for (int j = 0; j < 64; j++) { v[j] = xi[j] / 255.0 * 8.0 - 4.0; m += v[j]; }
        m /= 64.0;
        double var = 0;
        for (int j = 0; j < 64; j++) { double e = v[j] - m; var += e * e; }
        var /= 64.0;
        double sd = sqrt(var); if (sd < 1e-12) sd = 1.0;
        memcpy(med, v, sizeof(v));
        qsort(med, 64, sizeof(double), cmp_d);
        double median = 0.5 * (med[31] + med[32]);
        /* f1 spike, f8 MAD */
        double a1 = 0, a8 = 0;
        for (int j = 0; j < 64; j++) {
            double e = fabs(v[j] - median);
            if (e > a1) a1 = e; a8 += e;
        }
        f[0] = a1 / sd; f[7] = a8 / 64.0 / sd;
        /* movavg5 residual */
        cs[0] = 0;
        for (int j = 0; j < 64; j++) cs[j + 1] = cs[j] + v[j];
        double a2 = 0;
        for (int j = 0; j < 64; j++) {
            int lo = j >= 2 ? j - 2 : 0, hi = j <= 61 ? j + 3 : 64;
            double mv = (cs[hi] - cs[lo]) / (double)(hi - lo);
            double e = fabs(v[j] - mv);
            if (e > a2) a2 = e;
        }
        f[1] = a2 / sd;
        /* diffs */
        double a3 = 0, a4 = 0, e5 = 0;
        for (int j = 0; j < 63; j++) d1[j] = v[j + 1] - v[j];
        for (int j = 0; j < 62; j++) d2[j] = v[j + 2] - 2.0 * v[j + 1] + v[j];
        for (int j = 0; j < 62; j++) { double e = fabs(d2[j]); if (e > a3) a3 = e; }
        for (int j = 0; j < 63; j++) { double e = fabs(d1[j]); if (e > a4) a4 = e; e5 += d1[j] * d1[j]; }
        f[2] = a3 / sd; f[3] = a4 / sd;
        f[4] = sqrt(e5 / 63.0) / sd;
        /* split-mean level shifts on v and d1 */
        double tot = cs[64], a6 = 0;
        for (int t = 8; t <= 56; t++) {
            double pre = cs[t] / t, post = (tot - cs[t]) / (double)(64 - t);
            double e = fabs(pre - post);
            if (e > a6) a6 = e;
        }
        f[5] = a6 / sd;
        double mx = v[0], mn = v[0];
        for (int j = 1; j < 64; j++) { if (v[j] > mx) mx = v[j]; if (v[j] < mn) mn = v[j]; }
        f[6] = (mx - mn) / sd;
        cd1[0] = 0;
        for (int j = 0; j < 63; j++) cd1[j + 1] = cd1[j] + d1[j];
        double d1m = cd1[63] / 63.0, d1v = 0;
        for (int j = 0; j < 63; j++) { double e = d1[j] - d1m; d1v += e * e; }
        d1v /= 63.0;
        double d1s = sqrt(d1v); if (d1s < 1e-12) d1s = 1.0;
        double a9 = 0;
        for (int t = 8; t <= 56; t++) {
            double pre = cd1[t] / t, post = (cd1[63] - cd1[t]) / (double)(63 - t);
            double e = fabs(pre - post);
            if (e > a9) a9 = e;
        }
        f[8] = a9 / d1s;
        double ac = 0;
        for (int j = 0; j < 63; j++) ac += (v[j] - m) * (v[j + 1] - m);
        f[9] = ac / (63.0 * sd * sd);
        /* MLP head */
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += f[j] * W1[(long)j * H + u];
            hacc[u] = a > 0.0 ? a : 0.0;
        }
        int best = 0;
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++)
            for (int c = 0; c < C; c++) s[c] += hacc[u] * W2[(long)u * C + c];
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = c;
        unsigned char ob = (unsigned char)best;
        unsigned char hb[4] = {1, 0, 0, 0};
        fwrite(hb, 1, 4, stdout);
        fwrite(&ob, 1, 1, stdout);
    }
    return 0;
}
```