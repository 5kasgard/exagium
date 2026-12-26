```hypothesis
Family: label-anofeat — an additive (GAM-style) model over 12 engineered anomaly features, each non-linearly binned by training quantiles, with per-(feature,bin) table weights learned by softmax regression.
Why: the anomalies are structural, not pointwise-statistical — spikes dominate the max smoothed-residual features, level shifts show up in the split-half residual mean difference, frequency changes inflate diff std/max and residual spread. A per-byte linear table must discover these from raw quantized samples; binned engineered features isolate each mechanism with far fewer effective parameters, so 4000 training windows should separate the classes much more cleanly.
Infer cost stays tiny (a few passes over 64 bytes + 12 table lookups), likely below label-linear's 64×W dot product.
Result showing failure: dev accuracy at or below label-linear's, or dev/train gap showing the features don't transfer (float/binning mismatch between train and infer would show as degraded dev vs train).
```

```python
"""label-anofeat: additive binned-feature model for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
12 engineered features per 64-byte window (smoothed-residual extremes, split-half shift,
diff std/mad/max, level std, lag-1 corr, residual mad/sd, range), each binned into B=33
training-quantile bins; softmax over per-(feature,bin) table weights + bias, Adam full batch.
Weights format: int32 magic 0x31464E41, F, B, C; float32 edges[F][B-1];
float32 W[F*B][C]; float32 bias[C].  Feature/bin arithmetic matches infer.c exactly:
features in C double (same op order), binned as float32 against float32 edges (strict <)."""
import json, math, struct, sys

import numpy as np

F, B = 12, 33
MAGIC = 0x31464E41
EPOCHS, LR, L2 = 500, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(b):
    """Exactly mirrored in infer.c: double ops, same summation order."""
    n = len(b)
    x = [(b[t] / 255.0) * 8.0 - 4.0 for t in range(n)]
    s = [0.0] * n
    for t in range(n):
        lo = t - 2
        if lo < 0:
            lo = 0
        hi = t + 3
        if hi > n:
            hi = n
        acc = 0.0
        for u in range(lo, hi):
            acc += x[u]
        s[t] = acc / (hi - lo)
    r = [x[t] - s[t] for t in range(n)]
    ar = sorted((abs(v) for v in r), reverse=True)
    m = n - 1
    d = [x[t + 1] - x[t] for t in range(m)]
    mx = 0.0
    for v in x:
        mx += v
    mx /= n
    ss = 0.0
    for v in x:
        dv = v - mx
        ss += dv * dv
    sd_x = math.sqrt(ss / n)
    md = 0.0
    for v in d:
        md += v
    md /= m
    vd = 0.0
    for v in d:
        dv = v - md
        vd += dv * dv
    sd_d = math.sqrt(vd / m)
    mad_d = 0.0
    for v in d:
        mad_d += abs(v)
    mad_d /= m
    max_d = 0.0
    for v in d:
        if abs(v) > max_d:
            max_d = abs(v)
    m_r = 0.0
    for v in r:
        m_r += v
    m_r /= n
    mad_r = 0.0
    for v in r:
        mad_r += abs(v)
    mad_r /= n
    vr = 0.0
    for v in r:
        dv = v - m_r
        vr += dv * dv
    sd_r = math.sqrt(vr / n)
    h = n // 2
    m1 = 0.0
    for t in range(h):
        m1 += r[t]
    m1 /= h
    m2 = 0.0
    for t in range(h, n):
        m2 += r[t]
    m2 /= n - h
    corr = 0.0
    for t in range(m):
        corr += (x[t] - mx) * (x[t + 1] - mx)
    corr /= ss
    rng = max(x) - min(x)
    return [ar[0], ar[1], (ar[0] + ar[1] + ar[2] + ar[3]) / 4.0, abs(m1 - m2),
            sd_d, mad_d, max_d, sd_x, corr, mad_r, rng, sd_r]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(recs)
    Fv = np.empty((n, F), dtype=np.float64)
    for i, r in enumerate(recs):
        Fv[i] = features(r[:d])
    # bin edges: quantiles, exported as float32; binning also done in float32
    edges = np.empty((F, B - 1), dtype=np.float32)
    V32 = Fv.astype(np.float32)
    bins = np.empty((n, F), dtype=np.int64)
    for f in range(F):
        e = np.quantile(Fv[:, f], np.arange(1, B) / B).astype(np.float32)
        edges[f] = e
        bins[:, f] = np.searchsorted(e, V32[:, f])  # count of edges strictly < v
    Z = np.zeros((n, F * B), dtype=np.float64)
    Z[np.arange(n)[:, None], np.arange(F)[None, :] * B + bins] = 1.0
    W = np.zeros((F * B, C), dtype=np.float64)
    bias = np.zeros(C, dtype=np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(bias); vb = np.zeros_like(bias)
    for t in range(1, EPOCHS + 1):
        S = Z @ W + bias
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        gW = Z.T @ P / n + L2 * W
        gb = P.sum(axis=0) / n
        mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
        mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        bias -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, B, C)
    out += edges.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat infer: ./infer weights.bin in.rec N
 * Recomputes the 12 anomaly features (mirroring train.py's double arithmetic and
 * summation order), bins them as float32 against float32 edges (strict <), sums
 * per-(feature,bin) table weights plus bias, argmax. Output: one byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 12
#define BMAX 1024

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

/* mirrors train.py features() exactly: doubles, same order of operations */
static void features(const unsigned char *b, int n, double *fv) {
    double x[512], s[512], r[512], d[512];
    for (int t = 0; t < n; t++) x[t] = (b[t] / 255.0) * 8.0 - 4.0;
    for (int t = 0; t < n; t++) {
        int lo = t - 2; if (lo < 0) lo = 0;
        int hi = t + 3; if (hi > n) hi = n;
        double acc = 0.0;
        for (int u = lo; u < hi; u++) acc += x[u];
        s[t] = acc / (hi - lo);
    }
    for (int t = 0; t < n; t++) r[t] = x[t] - s[t];
    double ar[512];
    for (int t = 0; t < n; t++) ar[t] = fabs(r[t]);
    for (int i = 0; i < n; i++)          /* selection sort descending */
        for (int j = i + 1; j < n; j++)
            if (ar[j] > ar[i]) { double tmp = ar[i]; ar[i] = ar[j]; ar[j] = tmp; }
    int m = n - 1;
    for (int t = 0; t < m; t++) d[t] = x[t + 1] - x[t];
    double mx = 0.0;
    for (int t = 0; t < n; t++) mx += x[t];
    mx /= n;
    double ss = 0.0;
    for (int t = 0; t < n; t++) { double dv = x[t] - mx; ss += dv * dv; }
    double sd_x = sqrt(ss / n);
    double md = 0.0;
    for (int t = 0; t < m; t++) md += d[t];
    md /= m;
    double vd = 0.0;
    for (int t = 0; t < m; t++) { double dv = d[t] - md; vd += dv * dv; }
    double sd_d = sqrt(vd / m);
    double mad_d = 0.0;
    for (int t = 0; t < m; t++) mad_d += fabs(d[t]);
    mad_d /= m;
    double max_d = 0.0;
    for (int t = 0; t < m; t++) if (fabs(d[t]) > max_d) max_d = fabs(d[t]);
    double m_r = 0.0;
    for (int t = 0; t < n; t++) m_r += r[t];
    m_r /= n;
    double mad_r = 0.0;
    for (int t = 0; t < n; t++) mad_r += fabs(r[t]);
    mad_r /= n;
    double vr = 0.0;
    for (int t = 0; t < n; t++) { double dv = r[t] - m_r; vr += dv * dv; }
    double sd_r = sqrt(vr / n);
    int h = n / 2;
    double m1 = 0.0;
    for (int t = 0; t < h; t++) m1 += r[t];
    m1 /= h;
    double m2 = 0.0;
    for (int t = h; t < n; t++) m2 += r[t];
    m2 /= n - h;
    double corr = 0.0;
    for (int t = 0; t < m; t++) corr += (x[t] - mx) * (x[t + 1] - mx);
    corr /= ss;
    double lo = x[0], hi = x[0];
    for (int t = 1; t < n; t++) { if (x[t] < lo) lo = x[t]; if (x[t] > hi) hi = x[t]; }
    fv[0] = ar[0];
    fv[1] = ar[1];
    fv[2] = (ar[0] + ar[1] + ar[2] + ar[3]) / 4.0;
    fv[3] = fabs(m1 - m2);
    fv[4] = sd_d;
    fv[5] = mad_d;
    fv[6] = max_d;
    fv[7] = sd_x;
    fv[8] = corr;
    fv[9] = mad_r;
    fv[10] = hi - lo;
    fv[11] = sd_r;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int f = hd[1], B = hd[2], C = hd[3];
    if (f != F || B < 2 || B > BMAX || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)f * (B - 1) + (long)f * B * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *edges = (const float *)(hd + 4);
    const float *W = edges + (long)f * (B - 1);
    const float *bias = W + (long)f * B * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best = 0;
    double fv[F];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        features(xi, 64, fv);
        double sc[256];
        for (int c = 0; c < C; c++) sc[c] = bias[c];
        for (int j = 0; j < F; j++) {
            float v = (float)fv[j];
            const float *e = edges + (long)j * (B - 1);
            int idx = 0;
            for (int b = 0; b < B - 1; b++) if (e[b] < v) idx++;
            const float *row = W + ((long)j * B + idx) * C;
            for (int c = 0; c < C; c++) sc[c] += row[c];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```