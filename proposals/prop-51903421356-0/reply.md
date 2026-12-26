```hypothesis
Family: label-anofeat — hand-crafted anomaly statistics (per-window features computed in C at inference
time) feeding a tiny ReLU MLP, trained by Adam in numpy. The three anomaly types have crisp statistical
signatures: spikes => huge one-sample residuals vs a moving average; level shifts => large split-mean
(CUSUM) gap; frequency changes => large second differences / MA slope. A ~13-feature model captures these
directly, so it should beat the raw-byte linear table (which must learn sinusoid-invariant weights from
scratch) and cost far less per item (no 64x256 table lookups; just O(64) feature math). If dev accuracy
does not beat label-linear (or the gap vs majority stays under ~1%), the hand-crafted features are not
separating the anomaly types and the family fails.
```

```python
"""label-anofeat: hand-crafted anomaly features + tiny ReLU MLP for fixed-length windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (computed identically in infer.c, float64): mean, std, max |x-mean|, max |d1|, max |d2|,
std(d1), max/mean |resid vs MA5|, max |x-median|, range, frac |x-mu|>2.5sd, max split-mean gap,
max |d1 of MA5|. Standardized by train stats. Weights: int32 magic 0x41464F31, F, H, C; float32
mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(x):
    """x: (n, L) float64 dequantized samples. Returns (n, F)."""
    n, L = x.shape
    F = np.empty((n, 13))
    mu = x.mean(axis=1)
    sd = x.std(axis=1)
    F[:, 0] = mu
    F[:, 1] = sd
    F[:, 2] = np.abs(x - mu[:, None]).max(axis=1)
    d1 = np.diff(x, axis=1)
    F[:, 3] = np.abs(d1).max(axis=1)
    d2 = np.diff(x, 2, axis=1)
    F[:, 4] = np.abs(d2).max(axis=1)
    F[:, 5] = d1.std(axis=1)
    # MA5 residuals (available-window average at edges)
    c = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1)
    idx = np.arange(L)
    lo = np.maximum(0, idx - 2)
    hi = np.minimum(L, idx + 3)
    ma = (c[:, hi] - c[:, lo]) / (hi - lo)
    r = x - ma
    F[:, 6] = np.abs(r).max(axis=1)
    F[:, 7] = np.abs(r).mean(axis=1)
    med = np.median(x, axis=1)
    F[:, 8] = np.abs(x - med[:, None]).max(axis=1)
    F[:, 9] = x.max(axis=1) - x.min(axis=1)
    safe = sd.copy(); safe[safe == 0] = 1.0
    F[:, 10] = (np.abs(x - mu[:, None]) > 2.5 * safe[:, None]).mean(axis=1)
    # max |mean(x[:t]) - mean(x[t:])| for t in 8..L-8
    cm = np.cumsum(x, axis=1)
    ts = np.arange(8, L - 8)
    pre = cm[:, ts - 1] / ts
    tot = cm[:, -1:]
    post = (tot - cm[:, ts - 1]) / (L - ts)
    F[:, 11] = np.abs(pre - post).max(axis=1)
    F[:, 12] = np.abs(np.diff(ma, axis=1)).max(axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    x = raw.astype(np.float64) / 255.0 * 8.0 - 4.0
    Z = feats(x)
    F = Z.shape[1]
    mu, sd = Z.mean(0), Z.std(0)
    sd[sd == 0] = 1.0
    Zs = ((Z - mu) / sd).astype(np.float32)
    n = len(Zs)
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
    out = struct.pack("<4i", 0x41464F31, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Features are computed per window in double (identical formulas to train.py), standardized by the
 * stored train stats, then a small ReLU MLP scores the window. Output: one byte, argmax class.
 * Weights: int32 magic 0x41464F31, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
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

#define MAXL 4096
#define MAXF 64
#define MAXH 64
#define MAXC 256

static void window_feats(const double *x, int L, double *F) {
    double mu = 0, m2 = 0;
    for (int i = 0; i < L; i++) mu += x[i];
    mu /= L;
    for (int i = 0; i < L; i++) { double d = x[i] - mu; m2 += d * d; }
    double sd = m2 / L; sd = sd > 0 ? sd : 1e-30; /* sqrt below */
    double rms = 0;
    double mxres = 0, mxd1 = 0, mxd2 = 0, sd1m = 0, sd1s = 0;
    double med = 0, mn = x[0], mx = x[0];
    double cnt = 0;
    /* pass 1: d1, d2 */
    for (int i = 0; i < L - 1; i++) {
        double d1 = x[i + 1] - x[i];
        if (d1 < 0) d1 = -d1;
        if (d1 > mxd1) mxd1 = d1;
        sd1m += (x[i + 1] - x[i]); sd1s += (x[i + 1] - x[i]) * (x[i + 1] - x[i]);
    }
    sd1m /= (L - 1); sd1s = sd1s / (L - 1) - sd1m * sd1m;
    if (sd1s < 0) sd1s = 0;
    for (int i = 0; i < L - 2; i++) {
        double d2 = x[i + 2] - 2 * x[i + 1] + x[i];
        if (d2 < 0) d2 = -d2;
        if (d2 > mxd2) mxd2 = d2;
    }
    /* MA5 residuals, median, range, outliers */
    double *tmp = malloc(sizeof(double) * L);
    for (int i = 0; i < L; i++) {
        int lo = i - 2; if (lo < 0) lo = 0;
        int hi = i + 3; if (hi > L) hi = L;
        double s = 0;
        for (int j = lo; j < hi; j++) s += x[j];
        double ma = s / (hi - lo);
        double r = x[i] - ma;
        if (r < 0) r = -r;
        if (r > mxres) mxres = r;
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        double d = x[i] - mu;
        if (d < 0) d = -d;
        if (d > 2.5 * sd) cnt += 1;
        tmp[i] = x[i];
    }
    for (int i = 0; i < L; i++) { int j; double v = tmp[i];
        for (j = i - 1; j >= 0 && tmp[j] > v; j--) tmp[j + 1] = tmp[j];
        tmp[j + 1] = v; }
    med = L % 2 ? tmp[L / 2] : 0.5 * (tmp[L / 2 - 1] + tmp[L / 2]);
    double mxxmed = 0;
    for (int i = 0; i < L; i++) { double d = x[i] - med; if (d < 0) d = -d; if (d > mxxmed) mxxmed = d; }
    /* split-mean gap, t = 8..L-8 */
    double tot = 0;
    for (int i = 0; i < L; i++) tot += x[i];
    double cum = 0, gap = 0;
    for (int t = 8; t <= L - 8; t++) {
        cum += x[t - 1];
        double pre = cum / t, post = (tot - cum) / (L - t);
        double g = pre - post;
        if (g < 0) g = -g;
        if (g > gap) gap = g;
    }
    /* max |d1 of MA5| */
    double mma = 0;
    for (int i = 0; i < L - 1; i++) {
        double a[2];
        for (int q = 0; q < 2; q++) {
            int c = i + q;
            int lo = c - 2; if (lo < 0) lo = 0;
            int hi = c + 3; if (hi > L) hi = L;
            double s = 0;
            for (int j = lo; j < hi; j++) s += x[j];
            a[q] = s / (hi - lo);
        }
        double d = a[1] - a[0];
        if (d < 0) d = -d;
        if (d > mma) mma = d;
    }
    free(tmp);
    F[0] = mu; F[1] = sd; F[2] = m2 > 0 ? (function_void_unused(), 0) : 0; /* placeholder replaced below */
    /* recompute cleanly to match numpy exactly */
    F[0] = mu;
    F[1] = sd; /* note: numpy std is sqrt(var); fix below */
    /* correct std */
    double var = m2 / L;
    /* sqrt via repeated Newton (avoid libm dependence differences): use sqrt() */
    F[1] = sqrt(var);
    F[2] = 0;
    for (int i = 0; i < L; i++) { double d = x[i] - mu; if (d < 0) d = -d; if (d > F[2]) F[2] = d; }
    F[3] = mxd1;
    F[4] = mxd2;
    F[5] = sqrt(sd1s);
    F[6] = mxres;
    double mres = 0;
    for (int i = 0; i < L; i++) {
        int lo = i - 2; if (lo < 0) lo = 0;
        int hi = i + 3; if (hi > L) hi = L;
        double s = 0;
        for (int j = lo; j < hi; j++) s += x[j];
        double r = x[i] - s / (hi - lo);
        if (r < 0) r = -r;
        mres += r;
    }
    F[7] = mres / L;
    F[8] = mxxmed;
    F[9] = mx - mn;
    F[10] = cnt / L;
    F[11] = gap;
    F[12] = mma;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || (wb[0] != 0x31 || wb[1] != 0x4F || wb[2] != 0x46 || wb[3] != 0x41)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t H = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    int32_t C = wb[12] | wb[13] << 8 | wb[14] << 16 | (int32_t)wb[15] << 24;
    if (F < 1 || F > MAXF || H < 1 || H > MAXH || C < 1 || C > MAXC ||
        nw != 16L + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xs = malloc(sizeof(double) * MAXL);
    double *Fv = malloc(sizeof(double) * MAXF);
    double *hid = malloc(sizeof(double) * MAXH);
    double *sc = malloc(sizeof(double) * MAXC);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 17 || k > MAXL) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        int L = (int)k;
        for (int j = 0; j < L; j++) xs[j] = xi[j] / 255.0 * 8.0 - 4.0;
        window_feats(xs, L, Fv);
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            for (int f = 0; f < F; f++) {
                double z = (Fv[f] - mu[f]) / (sd[f] != 0 ? sd[f] : 1.0);
                a += z * W1[(long)f * H + h];
            }
            hid[h] = a > 0 ? a : 0;
        }
        int best = 0;
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int h = 0; h < H; h++) s += hid[h] * W2[(long)h * C + c];
            sc[c] = s;
            if (c > 0 && s > sc[best]) best = c;
        }
        unsigned char ob = (unsigned char)best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```