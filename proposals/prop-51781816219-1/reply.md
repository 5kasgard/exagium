```hypothesis
Family: "label-statfeat" — logistic regression over handcrafted time-series anomaly features (mean, std,
max |first diff|, max |second diff| for spikes, max short-window level shift, half-window diff-std log-ratio
and per-half max |diff| for frequency changes), z-scored with training statistics and class-weight balanced.
Why: the three injected anomaly types (spike, +6sd level shift, frequency change) each map almost linearly onto
one of these features, while raw-byte linear models must learn sinusoid-invariant detectors from scratch with
only 4000 examples; the feature map is sinusoid/phase invariant by construction. Cost: 8 features over 64 bytes
→ far fewer instructions per item than a 64×256 lookup table. Failure mode: if the generators make anomalies
subtle in these statistics (e.g. small phase-locked shifts), dev accuracy will fall to the majority floor
(~0.90) while label-linear beats it; that outcome falsifies the family.
```

```python
"""label-statfeat: class-balanced logistic regression over handcrafted anomaly statistics.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed fixed, single thread)
Features (double precision, on raw bytes): mean, std, max|first diff|, max|second diff|,
max over t of |mean(x[t-8:t])-mean(x[t:t+8])|, |log(std(D[:31])+1)-log(std(D[32:])+1)|,
max|D| in first half, max|D| in second half (D[i]=x[i+1]-x[i]).
Weights: int32 magic 0x53544131, F, C; float32 W[C][F] (z-scored features), float32 b[C]."""
import json, struct, sys
import numpy as np

SEED, STEPS, LR0, L2 = 1, 4000, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    # X: (n, d) uint8
    X = X.astype(np.float64)
    n, d = X.shape
    D = np.diff(X, axis=1)                      # (n, d-1)
    D2 = np.diff(X, 2, axis=1)                  # (n, d-2)
    h = min(8, d // 2)
    cs = np.cumsum(np.concatenate([np.zeros((n, 1)), X], axis=1), axis=1)
    shifts = np.zeros(n)
    for t in range(h, d - h + 1):
        m1 = (cs[:, t] - cs[:, t - h]) / h
        m2 = (cs[:, t + h] - cs[:, t]) / h
        shifts = np.maximum(shifts, np.abs(m1 - m2))
    s1 = D[:, : d // 2 - 1].std(axis=1)
    s2 = D[:, d // 2 :].std(axis=1)
    lr = np.abs(np.log(s1 + 1.0) - np.log(s2 + 1.0))
    F = np.column_stack([
        X.mean(axis=1),
        X.std(axis=1),
        np.abs(D).max(axis=1),
        np.abs(D2).max(axis=1),
        shifts,
        lr,
        np.abs(D[:, : d // 2]).max(axis=1),
        np.abs(D[:, d // 2 :]).max(axis=1),
    ])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    F = feats(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    Z = np.column_stack([Z, np.ones(n)])        # bias column
    k = Z.shape[1]
    cw = np.full(C, n / max(1, C * n))
    cnt = np.bincount(y, minlength=C)
    for c in range(C):
        cw[c] = n / (C * max(1, cnt[c]))
    W = np.zeros((C, k))
    sw = cw[y]
    t = 0
    for step in range(STEPS):
        s = Z @ W.T
        s = s - s.max(axis=1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        G = (P * sw[:, None]).T @ Z / sw.sum() + L2 * np.column_stack([W[:, :k - 1], np.zeros(C)])
        lr = LR0 / (1.0 + step / 500.0)
        W -= lr * G
        t += 1
    out = struct.pack("<4i", 0x53544131, F.shape[1], C, 0)
    out += W[:, :k - 1].astype("<f4").tobytes() + W[:, k - 1].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statfeat: ./infer weights.bin in.rec N — handcrafted anomaly features + linear classifier.
 * Weights: int32 magic 0x53544131, F, C, pad; float32 W[C][F]; float32 b[C]. Output: one byte per record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

#define MAXD 4096
#define MAXF 64

static double feats[MAXF];

static void compute_feats(const unsigned char *x, int d) {
    int nd = d - 1, h = d / 2 < 8 ? d / 2 : 8, hf = d / 2;
    double mean = 0, m2 = 0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    for (int i = 0; i < d; i++) { double v = x[i] - mean; m2 += v * v; }
    double sd = sqrt(m2 / d);
    double maxd1 = 0, maxd2 = 0, maxd1h = 0, maxd2h = 0;
    /* first and second diffs */
    double prev = 0, prev2 = 0;
    for (int i = 0; i < nd; i++) {
        double dv = (double)x[i + 1] - x[i];
        double a = fabs(dv);
        if (a > maxd1) maxd1 = a;
        if (i < hf) { if (a > maxd1h) maxd1h = a; }
        else if (a > maxd2h) maxd2h = a;
        if (i >= 1) {
            double d2v = dv - prev;
            if (fabs(d2v) > maxd2) maxd2 = fabs(d2v);
        }
        prev = dv;
    }
    (void)prev2;
    /* best short-window level shift */
    double csum[MAXD + 1]; csum[0] = 0;
    for (int i = 0; i < d; i++) csum[i + 1] = csum[i] + x[i];
    double shift = 0;
    for (int t = h; t <= d - h; t++) {
        double m1 = (csum[t] - csum[t - h]) / h;
        double m2s = (csum[t + h] - csum[t]) / h;
        double a = fabs(m1 - m2s);
        if (a > shift) shift = a;
    }
    /* std of diffs in the two halves, log-ratio */
    double s1 = 0, s2 = 0;
    int n1 = hf - 1, n2 = nd - hf;
    {   double m = 0, v = 0;
        for (int i = 0; i < n1; i++) m += (double)x[i + 1] - x[i];
        m /= n1;
        for (int i = 0; i < n1; i++) { double dv = (double)x[i + 1] - x[i] - m; v += dv * dv; }
        s1 = sqrt(v / n1);
    }
    {   double m = 0, v = 0;
        for (int i = 0; i < n2; i++) m += (double)x[hf + i + 1] - x[hf + i];
        m /= n2;
        for (int i = 0; i < n2; i++) { double dv = (double)x[hf + i + 1] - x[hf + i] - m; v += dv * dv; }
        s2 = sqrt(v / n2);
    }
    double lr = fabs(log(s1 + 1.0) - log(s2 + 1.0));
    feats[0] = mean; feats[1] = sd; feats[2] = maxd1; feats[3] = maxd2;
    feats[4] = shift; feats[5] = lr; feats[6] = maxd1h; feats[7] = maxd2h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544131) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > MAXF || C < 1 || C > 256 || nw != 16 + 4L * ((long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 4), *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k < 4 || (int)k > MAXD) { fprintf(stderr, "bad record %ld\n", i); return 3; }
        compute_feats(xi, (int)k);
        int best = 0; double bestv = -1e300;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += (double)W[(long)c * F + j] * feats[j];
            if (s > bestv) { bestv = s; best = c; }
        }
        unsigned char ob = (unsigned char)best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```