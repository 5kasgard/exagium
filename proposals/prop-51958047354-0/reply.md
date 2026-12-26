```hypothesis
Family: feat-anom2 — a two-layer MLP (10 hidden ReLU units) over 15 hand-crafted anomaly
statistics computed from the 64 decoded samples: level/trend stats (mean, std, range, best
split-point mean shift), spike stats (max |z|, tail fraction, max second difference, max
one-step curvature residual), and shape stats (zero crossings, autocorrelation peak and its
lag, mean/max |diff|, log energy ratio between the two halves, kurtosis). These directly
encode the three injected anomaly types (spike, level shift, frequency change), so a tiny
classifier on them should beat raw-byte linear tables (0.9595) and approach anomfeat
(0.9750) at a few thousand instructions per item since infer.c only does O(64) statistics
plus a 15→10→2 forward pass. Standardization is folded into the first-layer weights so the
C side needs no stored statistics. Failure signature: if dev accuracy stays at or below
label-linear's 0.9595, the features are not separating the anomaly types and the family
should be dropped.
```

```python
"""feat-anom2: MLP over hand-crafted anomaly statistics for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1)
Features (order fixed, must match infer.c):
  0 mean, 1 std, 2 max|z|, 3 frac|z|>3, 4 max|2nd diff|, 5 mean|diff|, 6 max|diff|,
  7 max split-mean shift, 8 zero crossings of centered x, 9 autocorr peak lag,
  10 autocorr peak value, 11 max |x[i]-(x[i-1]+x[i+1])/2|, 12 log(e2/e1) half-diff energy,
  13 kurtosis, 14 range.
Model: standardize features, 15->10 ReLU->2 softmax, full-batch Adam, folded standardization.
Weights file: int32 magic 0x32304641 ("AF02"), F, H, C; float32 W1[F*H] row-major, b1[H],
W2[H*C], b2[C] (all little-endian)."""
import json, struct, sys

import numpy as np

SEED, HID, EPOCHS, LR = 1, 10, 4000, 2e-3
NF = 15
MAGIC = 0x32304641  # "AF02"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(x):
    """x: float64 (n, 64) decoded samples -> (n, 15) features."""
    n = x.shape[0]
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-9
    z = (x - mu) / sd
    d = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    f_mean = mu[:, 0]
    f_std = sd[:, 0]
    f_zmax = np.abs(z).max(axis=1)
    f_z3 = (np.abs(z) > 3.0).mean(axis=1)
    f_d2max = np.abs(d2).max(axis=1)
    f_md = np.abs(d).mean(axis=1)
    f_Md = np.abs(d).max(axis=1)
    # best split-point mean shift (split positions 8..56)
    c = np.cumsum(x, axis=1)
    tot = c[:, 63]
    s = np.arange(8, 57)
    left = c[:, s - 1] / s
    right = (tot[:, None] - c[:, s - 1]) / (64 - s)
    f_shift = np.abs(right - left).max(axis=1)
    # zero crossings of centered signal
    f_zc = (np.diff(np.sign(x - mu), axis=1) != 0).sum(axis=1).astype(np.float64)
    # autocorrelation: peak value and lag over L = 2..32
    xc = x - mu
    r0 = (xc * xc).mean(axis=1) + 1e-9
    rs = np.stack([(xc[:, :64 - L] * xc[:, L:]).mean(axis=1) for L in range(1, 33)], axis=1)
    f_pk = rs[:, 1:].max(axis=1) / r0
    f_per = (rs[:, 1:].argmax(axis=1) + 2).astype(np.float64)
    # one-step curvature residual
    mid = (x[:, :-2] + x[:, 2:]) / 2.0
    f_loc = np.abs(x[:, 1:-1] - mid).max(axis=1)
    # diff-energy ratio between halves (d has 63 entries: 0..30 vs 31..62)
    e1 = (d[:, :31] ** 2).mean(axis=1)
    e2 = (d[:, 31:] ** 2).mean(axis=1)
    f_e = np.log((e2 + 1e-9) / (e1 + 1e-9))
    f_ku = (z ** 4).mean(axis=1)
    f_rng = x.max(axis=1) - x.min(axis=1)
    return np.stack([f_mean, f_std, f_zmax, f_z3, f_d2max, f_md, f_Md, f_shift,
                     f_zc, f_per, f_pk, f_loc, f_e, f_ku, f_rng], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    x = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    F = feats(x)
    mu_f, sd_f = F.mean(axis=0), F.std(axis=0)
    sd_f[sd_f == 0] = 1.0
    Z = ((F - mu_f) / sd_f).astype(np.float64)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = rng.uniform(-1, 1, (NF, HID)) * np.sqrt(6.0 / NF)
    b1 = np.zeros(HID)
    W2 = rng.uniform(-1, 1, (HID, C)) * np.sqrt(6.0 / HID)
    b2 = np.zeros(C)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in (W1, b1, W2, b2)]
    params = [W1, b1, W2, b2]
    t = 0
    for _ in range(EPOCHS):
        a = Z @ W1 + b1
        h = np.maximum(a, 0.0)
        S = h @ W2 + b2
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        G = (P / n)
        gh = (G @ W2.T) * (a > 0)
        grads = [Z.T @ gh, gh.sum(axis=0), h.T @ G, G.sum(axis=0)]
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9
            m += 0.1 * gr
            v *= 0.999
            v += 0.001 * gr * gr
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # fold standardization into layer 1: pre = ((F-mu)/sd)@W1 + b1 == F@W1' + b1'
    W1e = (W1 / sd_f[:, None])
    b1e = b1 + (mu_f / sd_f) @ W1
    out = struct.pack("<4i", MAGIC, NF, HID, C)
    out += W1e.astype("<f4").tobytes()
    out += b1e.astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes()
    out += params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-anom2 inference: ./infer weights.bin in.rec N
 * Reads the AF02 weights (magic, F, H, C; float32 W1[F*H], b1[H], W2[H*C], b2[C]) and
 * N 64-byte records; writes N 1-byte class records to stdout. Features computed in double,
 * same order and formulas as train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 15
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

static void compute_feats(const unsigned char *xi, double *f, double *x, double *d) {
    int i;
    for (i = 0; i < D; i++) x[i] = xi[i] * 8.0 / 255.0 - 4.0;
    for (i = 0; i < D - 1; i++) d[i] = x[i + 1] - x[i];
    double m = 0.0;
    for (i = 0; i < D; i++) m += x[i];
    m /= D;
    double var = 0.0;
    for (i = 0; i < D; i++) var += (x[i] - m) * (x[i] - m);
    var /= D;
    double sd = sqrt(var) + 1e-9;
    double zmax = 0.0, z3 = 0.0, kurt = 0.0, mn = x[0], mx = x[0];
    for (i = 0; i < D; i++) {
        double z = (x[i] - m) / sd, az = fabs(z);
        if (az > zmax) zmax = az;
        if (az > 3.0) z3 += 1.0;
        kurt += z * z * z * z;
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    z3 /= D; kurt /= D;
    double d2max = 0.0;
    for (i = 0; i < D - 2; i++) {
        double a = fabs(x[i + 2] - 2.0 * x[i + 1] + x[i]);
        if (a > d2max) d2max = a;
    }
    double md = 0.0, Md = 0.0, e1 = 0.0, e2 = 0.0;
    for (i = 0; i < D - 1; i++) {
        double ad = fabs(d[i]);
        md += ad;
        if (ad > Md) Md = ad;
        if (i < 31) e1 += d[i] * d[i]; else e2 += d[i] * d[i];
    }
    md /= (D - 1);
    e1 /= 31.0; e2 /= 32.0;
    double le = log((e2 + 1e-9) / (e1 + 1e-9));
    /* best split-mean shift, split points s = 8..56 */
    double cs[D];
    cs[0] = x[0];
    for (i = 1; i < D; i++) cs[i] = cs[i - 1] + x[i];
    double shift = 0.0;
    for (int s = 8; s <= 56; s++) {
        double l = cs[s - 1] / s;
        double r = (cs[D - 1] - cs[s - 1]) / (double)(D - s);
        double a = fabs(r - l);
        if (a > shift) shift = a;
    }
    /* zero crossings of centered signal */
    int zc = 0, prev = x[0] > m;
    for (i = 1; i < D; i++) {
        int cur = x[i] > m;
        if (cur != prev) zc++;
        prev = cur;
    }
    /* autocorrelation peak over L = 2..32 */
    double xc[D], r0 = 0.0;
    for (i = 0; i < D; i++) { xc[i] = x[i] - m; r0 += xc[i] * xc[i]; }
    r0 = r0 / D + 1e-9;
    double pk = 0.0, per = 2.0;
    for (int L = 2; L <= 32; L++) {
        double r = 0.0;
        for (i = 0; i < D - L; i++) r += xc[i] * xc[i + L];
        r /= (D - L);
        if (r / r0 > pk) { pk = r / r0; per = (double)L; }
    }
    /* one-step curvature residual */
    double loc = 0.0;
    for (i = 1; i < D - 1; i++) {
        double a = fabs(x[i] - (x[i - 1] + x[i + 1]) / 2.0);
        if (a > loc) loc = a;
    }
    f[0] = m; f[1] = sd; f[2] = zmax; f[3] = z3; f[4] = d2max; f[5] = md; f[6] = Md;
    f[7] = shift; f[8] = (double)zc; f[9] = per; f[10] = pk; f[11] = loc;
    f[12] = le; f[13] = kurt; f[14] = mx - mn;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = (int32_t)(wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24);
    int32_t iF = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | (uint32_t)wb[7] << 24);
    int32_t H = (int32_t)(wb[8] | wb[9] << 8 | wb[10] << 16 | (uint32_t)wb[11] << 24);
    int32_t C = (int32_t)(wb[12] | wb[13] << 8 | wb[14] << 16 | (uint32_t)wb[15] << 24);
    if (magic != 0x32304641 || iF != NF || H < 1 || H > 1024 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)NF * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W1 = (const float *)(wb + 16);
    const float *b1 = W1 + (long)NF * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;
    double *x = malloc(sizeof(double) * D);
    double *d = malloc(sizeof(double) * (D - 1));
    double *f = malloc(sizeof(double) * NF);
    double *h = malloc(sizeof(double) * H);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        compute_feats(xi, f, x, d);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < NF; j++) a += f[j] * (double)W1[(long)j * H + u];
            h[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double a = b2[c];
            for (int u = 0; u < H; u++) a += h[u] * (double)W2[(long)u * C + c];
            s[c] = a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```