```hypothesis
Family: label-resfeat — handcrafted residual/shape features + standardized logistic regression.
Anomalies here are local events (spike, level shift, frequency change) on smooth noisy sinusoids.
A per-byte table linear model must learn the sinusoid shape implicitly; explicit features
(residual vs. a moving-average smooth, first/second-half means, diff statistics) expose exactly
those events directly, so a tiny logistic head should beat label-linear at far lower per-item cost
(12 float features vs. 64 table lookups × classes).
Failure signature: if dev accuracy of label-resfeat is <= label-linear's, the sinusoid-shape
confounds dominate and the feature set is inadequate; drop the family.
```
```python
"""label-resfeat: handcrafted residual/shape features + logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, deterministic, single thread)
Dequantize bytes to signal s = x/255*8 - 4, compute F features, z-score, train softmax regression
with Adam, export: int32 magic 'FRF1', F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys
import numpy as np

SEED, LR, L2, EPOCHS, BATCH = 1, 0.05, 1e-4, 300, 64
MAGIC = 0x31524646  # 'FRF1'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    s = X.astype(np.float64) / 255.0 * 8.0 - 4.0  # dequantize
    n, d = s.shape
    out = []
    out.append(s.mean(1))
    out.append(s.std(1))
    h = d // 2
    out.append(s[:, :h].mean(1))
    out.append(s[:, h:].mean(1))
    out.append(s[:, h:].mean(1) - s[:, :h].mean(1))
    dif = np.diff(s, axis=1)
    out.append(dif.std(1))
    out.append(np.abs(dif).mean(1))
    # residual vs centered moving average, window 5
    pad = np.pad(s, ((0, 0), (2, 2)), mode="edge")
    kern = np.ones(5) / 5.0
    sm = (np.stack([pad[:, i:i + d] for i in range(5)], 0).sum(0)) / 5.0
    r = s - sm
    out.append(np.abs(r).max(1))
    out.append(r.std(1))
    # residual vs wider smooth, window 9
    pad9 = np.pad(s, ((0, 0), (4, 4)), mode="edge")
    sm9 = np.zeros_like(s)
    for i in range(9):
        sm9 += pad9[:, i:i + d]
    r9 = s - sm9 / 9.0
    out.append(np.abs(r9).max(1))
    out.append(r9.std(1))
    t = (np.arange(d) - (d - 1) / 2.0) / (d - 1) / 2.0
    slope = (s - s.mean(1, keepdims=True)) @ t / (t @ t)
    out.append(slope)
    out.append(s.max(1) - s.min(1))
    return np.stack(out, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W = np.zeros((F.shape[1], C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    Y = np.eye(C, dtype=np.float32)[y]
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            zb, yb = Z[idx], Y[idx]
            S = zb @ W + b
            S = S - S.max(1, keepdims=True)
            P = np.exp(S); P /= P.sum(1, keepdims=True)
            G = (P - yb) / len(idx)
            gW = zb.T @ G + L2 * W
            gb = G.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    Fl = F.shape[1]
    out = struct.pack("<3i", MAGIC, Fl, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-resfeat infer: ./infer weights.bin in.rec N
 * Weights: int32 magic 'FRF1', F, C; float32 mu[F], sd[F], W[F][C], b[C].
 * Each input record: 64 bytes; output record: 1 byte class index (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define MAGIC 0x31524646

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || (nw - 12) % 4 != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int F, C;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 12 - 4, 4);
    if (magic != MAGIC || F < 1 || F > 4096 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long expect = 12 + 4L * (2L * F + (long)F * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float s[D], sm[D], sm9[D], r[D], r9[D], Fv[64];
    double sl_t = 0.0;
    for (int i = 0; i < D; i++) { double t = (i - (D - 1) / 2.0) / ((D - 1) / 2.0); sl_t += t * t; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double mean = 0.0, m1 = 0.0, m2 = 0.0, mn = 1e9, mx = -1e9;
        for (int j = 0; j < D; j++) {
            s[j] = xi[j] / 255.0f * 8.0f - 4.0f;
            mean += s[j];
            if (j < D / 2) m1 += s[j]; else m2 += s[j];
            if (s[j] < mn) mn = s[j];
            if (s[j] > mx) mx = s[j];
            /* centered moving average, window 5 (edge pad) */
            double a = 0.0;
            for (int o = -2; o <= 2; o++) {
                int jj = j + o; if (jj < 0) jj = 0; if (jj >= D) jj = D - 1;
                a += s[jj];
            }
            sm[j] = (float)(a / 5.0);
            double a9 = 0.0;
            for (int o = -4; o <= 4; o++) {
                int jj = j + o; if (jj < 0) jj = 0; if (jj >= D) jj = D - 1;
                a9 += s[jj];
            }
            sm9[j] = (float)(a9 / 9.0);
        }
        mean /= D; m1 /= (D / 2); m2 /= (D - D / 2);
        double ds = 0.0, dad = 0.0, rs = 0.0, rs9 = 0.0, rmax = 0.0, r9max = 0.0, slope = 0.0;
        for (int j = 0; j < D; j++) {
            r[j] = s[j] - sm[j]; r9[j] = s[j] - sm9[j];
            rs += r[j] * r[j]; rs9 += r9[j] * r9[j];
            if (fabs(r[j]) > rmax) rmax = fabs(r[j]);
            if (fabs(r9[j]) > r9max) r9max = fabs(r9[j]);
            if (j + 1 < D) {
                double dd = s[j + 1] - s[j];
                ds += dd * dd; dad += fabs(dd);
            }
            double t = (j - (D - 1) / 2.0) / ((D - 1) / 2.0);
            slope += (s[j] - mean) * t;
        }
        slope /= sl_t;
        int nD = D - 1;
        Fv[0] = (float)mean; Fv[1] = (float)sqrt(rs / D + 0.0) * 0.0f;
        /* std of s */
        { double v = 0; for (int j = 0; j < D; j++) { double e = s[j] - mean; v += e * e; } Fv[1] = (float)sqrt(v / D); }
        Fv[2] = (float)m1; Fv[3] = (float)m2; Fv[4] = (float)(m2 - m1);
        Fv[5] = (float)sqrt(ds / nD); Fv[6] = (float)(dad / nD);
        Fv[7] = (float)rmax; Fv[8] = (float)sqrt(rs / D);
        Fv[9] = (float)r9max; Fv[10] = (float)sqrt(rs9 / D);
        Fv[11] = (float)slope; Fv[12] = (float)(mx - mn);
        float sc[256];
        for (int c = 0; c < C; c++) {
            double z = b[c];
            for (int f = 0; f < F; f++) z += ((Fv[f] - mu[f]) / sd[f]) * W[(long)f * C + c];
            sc[c] = (float)z;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```