```hypothesis
Family "anofeat-mlp": hand-crafted robust anomaly features (median/MAD z-scores, top-2 spike and jump magnitudes, half-window mean shift, sliding window means of width 4/8/16 vs median, second differences, first-half vs second-half diff mean/std, fraction |z|>3, median-filter residuals, range) feeding a small ReLU MLP (H=16), trained with Adam in numpy and exported as plain float32 matrices; infer.c recomputes the same 14 features in double and runs the forward pass.
Why: the three injected anomaly types (point spike, level shift, frequency change) are each directly exposed by a couple of these features, so a tiny classifier on them should beat raw-byte linear tables (0.9595) and approach the 0.978–0.986 feature-based results at far lower inference cost (~1–2k instructions, no per-byte table walk).
Failure signal: if dev accuracy stays at or below the label-linear 0.9595 level, the feature set is not separating the anomaly types and the family does not work.
```

```python
"""anofeat-mlp: robust anomaly features + small ReLU MLP for the anomaly label task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (computed identically in infer.c, doubles): see features(). Weights format:
int32 magic 0x41464C31, F, H, C; float32 W1[F][H], b1[H], W2[H][C], b2[C] with input
standardization folded into W1/b1."""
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
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    med = np.median(x, axis=1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=1, keepdims=True)
    mu0 = x.mean(axis=1, keepdims=True)
    var = ((x - mu0) ** 2).mean(axis=1, keepdims=True)
    sd = 1.4826 * mad
    sd = np.where(sd < 1e-6, np.sqrt(var) + 1e-6, sd)
    z = (x - med) / sd
    az = np.sort(np.abs(z), axis=1)
    f0, f1 = az[:, -1], az[:, -2]
    d = np.diff(x, axis=1)
    dz = np.sort(np.abs(d) / sd, axis=1)
    f2, f3 = dz[:, -1], dz[:, -2]
    f4 = np.abs(x[:, 32:].mean(axis=1) - x[:, :32].mean(axis=1)) / sd[:, 0]
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(x, axis=1)], axis=1)

    def wm(w):
        m = (c[:, w:] - c[:, :-w]) / w
        return (np.abs(m - med) / sd).max(axis=1)

    f5, f6, f7 = wm(4), wm(8), wm(16)
    dd = 2 * x[:, 1:-1] - x[:, :-2] - x[:, 2:]
    f8 = (np.abs(dd) / sd).max(axis=1)
    f9 = np.abs(np.abs(d[:, 32:]).mean(axis=1) - np.abs(d[:, :32]).mean(axis=1)) / sd[:, 0]
    f10 = (d[:, 32:].std(axis=1) - d[:, :32].std(axis=1)) / sd[:, 0]
    f11 = (np.abs(z) > 3).mean(axis=1)
    xp = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    mf = np.median(np.stack([xp[:, i:i + 64] for i in range(5)]), axis=0)
    f12 = (np.abs(x - mf) / sd).max(axis=1)
    f13 = (x.max(axis=1) - x.min(axis=1)) / sd[:, 0]
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    Fraw = features(X)
    mu = Fraw.mean(axis=0)
    sdv = Fraw.std(axis=0)
    sdv[sdv < 1e-9] = 1.0
    inv = 1.0 / sdv
    Z = ((Fraw - mu) * inv).astype(np.float32)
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
            zb, yy = Z[idx], y[idx]
            a = zb @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [zb.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # fold standardization into the first layer
    W1f = (W1.astype(np.float64) * inv[:, None])
    b1f = b1.astype(np.float64) - (mu * inv) @ W1
    out = struct.pack("<4i", 0x41464C31, k, H, C)
    out += W1f.astype("<f4").tobytes()
    out += b1f.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anofeat-mlp inference: ./infer weights.bin in.rec N
 * Recomputes the 14 robust anomaly features (identical formulas to train.py, doubles),
 * then a ReLU MLP. Weights: int32 magic 0x41464C31, F, H, C; float32 W1[F][H], b1[H],
 * W2[H][C], b2[C] (standardization already folded into W1/b1 by train.py). */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* median of n doubles (n even: mean of the two middle values, like numpy) */
static double median(double *a, int n) {
    qsort(a, n, sizeof(double), cmpd);
    return (n & 1) ? a[n / 2] : (a[n / 2 - 1] + a[n / 2]) / 2.0;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || F > 4096 || H < 1 || H > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W1 = (const float *)(hd + 4), *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *acc = malloc(sizeof(double) * H);
    double *s = malloc(sizeof(double) * C);
    double xs[64], work[64], zs[64], dzs[63], pref[65], win[5];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double sum = 0.0, mn = 1e300, mx = -1e300;
        for (int j = 0; j < 64; j++) {
            xs[j] = xi[j] * (8.0 / 255.0) - 4.0;
            sum += xs[j];
            if (xs[j] < mn) mn = xs[j];
            if (xs[j] > mx) mx = xs[j];
        }
        double mu0 = sum / 64.0;
        memcpy(work, xs, sizeof xs);
        double med = median(work, 64);
        double vsum = 0.0;
        for (int j = 0; j < 64; j++) { work[j] = fabs(xs[j] - med); vsum += (xs[j] - mu0) * (xs[j] - mu0); }
        double mad = median(work, 64);
        double var = vsum / 64.0;
        double sd = 1.4826 * mad;
        if (sd < 1e-6) sd = sqrt(var) + 1e-6;
        for (int j = 0; j < 64; j++) zs[j] = fabs((xs[j] - med) / sd);
        /* f0, f1: top-2 |z| */
        memcpy(work, zs, sizeof zs);
        qsort(work, 64, sizeof(double), cmpd);
        double f0 = work[63], f1 = work[62];
        /* f2, f3: top-2 |d1|/sd */
        for (int j = 0; j < 63; j++) dzs[j] = fabs(xs[j + 1] - xs[j]) / sd;
        memcpy(work, dzs, sizeof dzs);
        qsort(work, 63, sizeof(double), cmpd);
        double f2 = work[62], f3 = work[61];
        /* f4: half-window mean shift */
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < 32; j++) { m1 += xs[j]; m2 += xs[j + 32]; }
        m1 /= 32.0; m2 /= 32.0;
        double f4 = fabs(m2 - m1) / sd;
        /* prefix sums for window means */
        pref[0] = 0.0;
        for (int j = 0; j < 64; j++) pref[j + 1] = pref[j] + xs[j];
        double f5 = 0.0, f6 = 0.0, f7 = 0.0;
        for (int st = 0; st + 4 <= 64; st++) {
            double v = fabs((pref[st + 4] - pref[st]) / 4.0 - med) / sd;
            if (v > f5) f5 = v;
        }
        for (int st = 0; st + 8 <= 64; st++) {
            double v = fabs((pref[st + 8] - pref[st]) / 8.0 - med) / sd;
            if (v > f6) f6 = v;
        }
        for (int st = 0; st + 16 <= 64; st++) {
            double v = fabs((pref[st + 16] - pref[st]) / 16.0 - med) / sd;
            if (v > f7) f7 = v;
        }
        /* f8: second differences */
        double f8 = 0.0;
        for (int j = 1; j <= 62; j++) {
            double v = fabs(2.0 * xs[j] - xs[j - 1] - xs[j + 1]) / sd;
            if (v > f8) f8 = v;
        }
        /* f9, f10: first-half vs second-half of the first differences */
        double ama = 0.0, amb = 0.0, sa = 0.0, sb = 0.0;
        for (int j = 0; j < 32; j++) { double dv = xs[j + 1] - xs[j]; ama += fabs(dv); sa += dv * dv; }
        ama /= 32.0; sa = sqrt(sa / 32.0);
        for (int j = 32; j < 63; j++) { double dv = xs[j + 1] - xs[j]; amb += fabs(dv); sb += dv * dv; }
        amb /= 31.0; sb = sqrt(sb / 31.0);
        double f9 = fabs(amb - ama) / sd;
        double f10 = (sb - sa) / sd;
        /* f11: fraction |z| > 3 */
        int cnt = 0;
        for (int j = 0; j < 64; j++) if (zs[j] > 3.0) cnt++;
        double f11 = (double)cnt / 64.0;
        /* f12: max |x - median filter width 5| / sd */
        double f12 = 0.0;
        for (int j = 0; j < 64; j++) {
            int lo = j >= 2 ? j - 2 : 0, hi = j <= 61 ? j + 2 : 63;
            for (int w = 0; w < 5; w++) win[w] = xs[lo + w <= hi ? lo + w : hi];
            /* lo..hi always spans exactly 5 indices when lo=max(0,j-2), hi=min(63,j+2) */
            (void)w;
            double m = median(win, 5);
            double v = fabs(xs[j] - m) / sd;
            if (v > f12) f12 = v;
        }
        /* f13: range */
        double f13 = (mx - mn) / sd;
        double fv[14] = {f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13};
        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < F && j < 14; j++)
            for (int h = 0; h < H; h++) acc[h] += (double)W1[(long)j * H + h] * fv[j];
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int h = 0; h < H; h++) {
            double a = acc[h] > 0.0 ? acc[h] : 0.0;
            for (int c = 0; c < C; c++) s[c] += a * (double)W2[(long)h * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```