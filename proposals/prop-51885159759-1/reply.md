```hypothesis
Family: label-resid-feat — logistic regression on hand-crafted residual/difference features of the 64-byte window, not on raw bytes.
Why: the three anomaly types have crisp signatures in discrete differences. A spike gives huge |second difference|; a level shift gives a large step in the first difference (max|d1|, mean d1); a frequency change leaves the per-position raw-byte distribution unchanged (so label-linear can't see it) but changes the local roughness: mean |d2| and sign-change counts of d1 in the first vs second half differ. Raw per-position |d2| features (62) plus 11 global stats, standardized on train, should separate nearly all anomalies with a cheap linear score.
Cost: O(64) adds/mults per item after feature extraction — comparable to or below label-linear's 64×2 table lookups, no large tables.
What would show failure: if dev accuracy is at or below the label-linear baseline, the features don't capture the injected anomalies (e.g. frequency change is too subtle at scale 2), and the family should be dropped.
```

```python
"""label-resid-feat: logistic regression on difference/residual features of fixed 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: full-batch Adam, no RNG)
Features (73): |second difference| at each of 62 positions; mean|d2| first/second half, their ratio,
sign-change counts of d1 in each half, mean d1, max|d1|, std of v overall/first/second half, |mean halves diff|,
where v[i] = byte*8/255 - 4. Weights file: int32 magic 0x31464E41, int32 nf=73,
float32 mu[nf], invsd[nf], w[nf], b. Score = b + sum w*(f-mu)*invsd; class 1 iff score > 0."""
import json, struct, sys

import numpy as np

NF = 73
LR, STEPS, LAM = 0.05, 2000, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(v, axis=1)                      # (n, 63)
    a2 = np.abs(np.diff(d1, axis=1))             # (n, 62)
    m2a = a2[:, :31].mean(1)
    m2b = a2[:, 31:].mean(1)
    r = m2b / (m2a + 1e-6)
    s1 = np.sign(d1)
    sca = (s1[:, 1:32] != s1[:, 0:31]).sum(1).astype(np.float64)
    scb = (s1[:, 33:] != s1[:, 32:62]).sum(1).astype(np.float64)
    md1 = d1.mean(1)
    mx1 = np.abs(d1).max(1)
    stdv = v.std(1)
    stdv1 = v[:, :32].std(1)
    stdv2 = v[:, 32:].std(1)
    dm = np.abs(v[:, :32].mean(1) - v[:, 32:].mean(1))
    return np.column_stack([a2, m2a, m2b, r, sca, scb, md1, mx1, stdv, stdv1, stdv2, dm])


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    sw = np.where(y > 0, n / (2.0 * max((y > 0).sum(), 1)), n / (2.0 * max((y == 0).sum(), 1)))
    ssum = sw.sum()
    w = np.zeros(NF)
    b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF)
    mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        z = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        e = sw * (p - y) / ssum
        gw = Z.T @ e + LAM * w
        gb = e.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    inv = 1.0 / sd
    out = struct.pack("<ii", 0x31464E41, NF)
    out += mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid-feat: ./infer weights.bin in.rec N
 * Reads the feature-space logistic weights (magic 0x31464E41, nf, mu[nf], invsd[nf], w[nf], b),
 * recomputes the 73 difference features per 64-byte record, scores, writes one class byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 73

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

static int sgn(double x) { return (x > 0) - (x < 0); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x31464E41 || nf != NF || nw != 8 + 4L * (3 * nf + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8), *inv = mu + nf, *w = inv + nf;
    float bf; memcpy(&bf, w + nf, 4); double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[64], d1[63], f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) v[j] = xi[j] * (8.0 / 255.0) - 4.0;
        for (int j = 0; j < 63; j++) d1[j] = v[j + 1] - v[j];
        double m2a = 0, m2b = 0;
        for (int j = 0; j < 62; j++) {
            f[j] = fabs(d1[j + 1] - d1[j]);
            if (j < 31) m2a += f[j]; else m2b += f[j];
        }
        m2a /= 31.0; m2b /= 31.0;
        f[62] = m2a; f[63] = m2b; f[64] = m2b / (m2a + 1e-6);
        int sca = 0, scb = 0;
        for (int j = 0; j < 31; j++) if (sgn(d1[j + 1]) != sgn(d1[j])) sca++;
        for (int j = 32; j < 62; j++) if (sgn(d1[j + 1]) != sgn(d1[j])) scb++;
        f[65] = sca; f[66] = scb;
        double md1 = 0, mx1 = 0;
        for (int j = 0; j < 63; j++) { md1 += d1[j]; if (fabs(d1[j]) > mx1) mx1 = fabs(d1[j]); }
        md1 /= 63.0;
        f[67] = md1; f[68] = mx1;
        double mv = 0; for (int j = 0; j < 64; j++) mv += v[j]; mv /= 64.0;
        double s1 = 0, mv1 = 0, mv2 = 0;
        for (int j = 0; j < 32; j++) { s1 += (v[j] - mv) * (v[j] - mv); mv1 += v[j]; }
        for (int j = 32; j < 64; j++) { s1 += (v[j] - mv) * (v[j] - mv); mv2 += v[j]; }
        mv1 /= 32.0; mv2 /= 32.0;
        f[69] = sqrt(s1 / 64.0);
        double s2 = 0, s3 = 0;
        for (int j = 0; j < 32; j++) s2 += (v[j] - mv1) * (v[j] - mv1);
        for (int j = 32; j < 64; j++) s3 += (v[j] - mv2) * (v[j] - mv2);
        f[70] = sqrt(s2 / 32.0); f[71] = sqrt(s3 / 32.0);
        f[72] = fabs(mv1 - mv2);
        double s = b;
        for (int j = 0; j < NF; j++) s += (double)w[j] * (f[j] - (double)mu[j]) * (double)inv[j];
        unsigned char best = s > 0.0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```