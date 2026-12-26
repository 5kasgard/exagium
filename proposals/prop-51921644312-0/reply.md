```hypothesis
Family: label-anofeat — a hand-crafted anomaly-feature extractor (per-block means/stds, first/second
difference statistics, spike counts, zero crossings, block-mean range, block-std ratio) feeding an
L2 logistic model (IRLS), standardized with training-set moments.
Why it should do well: all three injected anomalies have direct linear signatures in these features —
a spike gives an extreme max|diff|/count(|diff|>4), a level shift gives block-mean range and one large
diff, a frequency change shifts zero-crossing rate, diff std and block-std ratio. The sinusoid baseline
has stable, low values for all of them, so a linear separator on ~21 standardized features should beat
the 64*256-byte linear table of label-linear (which must learn the same shape implicitly) while
generalizing from only 4000 examples.
Cost: inference is O(d) adds/multiplies per item, far below the d*W table lookups of label-linear.
Failure mode: if the quantized sinusoid phase/amplitude varies enough that these features overlap
heavily between classes, dev accuracy will fall to the ~0.90 majority/label-linear level; then this
family does not help.
```

```python
"""label-anofeat: hand-crafted anomaly features + L2 logistic (IRLS) for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single thread)
Hyper-parameters (ridge lambda) chosen on the card's tuning split (last 20% of train.in, file order),
then refit on all of train. Weights format: int32 magic 0x414E4431, int32 d, int32 k;
float32 mu[k], sd[k], w[k], b[1]. Score = b + sum w_i * (f_i - mu_i)/sd_i; class 1 iff score > 0."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x414E4431
LAMBDAS = [0.01, 0.1, 1.0, 10.0, 100.0]
EPS = 1e-6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, d) uint8. Requires d % 4 == 0 and d >= 8.
    y = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n, d = y.shape
    B, L = 4, d // 4
    f = []
    for b in range(B):
        blk = y[:, b * L:(b + 1) * L]
        f.append(blk.mean(axis=1))
        f.append(blk.std(axis=1))
    f.append(y.mean(axis=1))
    f.append(y.std(axis=1))
    d1 = np.diff(y, axis=1)
    f.append(np.abs(d1).max(axis=1))
    f.append(np.abs(d1).mean(axis=1))
    f.append(d1.std(axis=1))
    f.append((np.abs(d1) > 2.0).sum(axis=1).astype(np.float64))
    f.append((np.abs(d1) > 4.0).sum(axis=1).astype(np.float64))
    d2 = np.diff(y, 2, axis=1)
    f.append(np.abs(d2).max(axis=1))
    f.append(np.abs(d2).mean(axis=1))
    dm = y - y.mean(axis=1, keepdims=True)
    f.append(((dm[:, 1:] * dm[:, :-1]) < 0.0).sum(axis=1).astype(np.float64))
    f.append(np.abs(y[:, 2:] - y[:, :-2]).mean(axis=1))
    bmeans = np.stack([y[:, b * L:(b + 1) * L].mean(axis=1) for b in range(B)], axis=1)
    bstds = np.stack([y[:, b * L:(b + 1) * L].std(axis=1) for b in range(B)], axis=1)
    f.append(bmeans.max(axis=1) - bmeans.min(axis=1))
    f.append(np.log(bstds.max(axis=1) / np.maximum(bstds.min(axis=1), EPS) + EPS))
    return np.stack(f, axis=1)


def fit(F, y, lam):
    n, k = F.shape
    X = np.hstack([F, np.ones((n, 1))])
    W = np.zeros(k + 1)
    for _ in range(40):
        z = X @ W
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        s = p * (1 - p)
        H = (X * s[:, None]).T @ X
        g = X.T @ (p - y)
        H[np.arange(k), np.arange(k)] += lam
        g[:k] += lam * W[:k]
        try:
            step = np.linalg.solve(H + 1e-9 * np.eye(k + 1), g)
        except np.linalg.LinAlgError:
            break
        W = W - step
        if np.max(np.abs(step)) < 1e-10:
            break
    return W[:k], W[k]


def main():
    card = json.load(open(sys.argv[1]))
    dcard = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, dcard)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    if X.shape[0] != y.shape[0] or dcard < 8 or dcard % 4:
        raise SystemExit("bad card/data shape")
    n = X.shape[0]
    ntune = n - n // 5  # tuning split: last 20%, file order
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < EPS] = 1.0
    Fs = (F - mu) / sd
    best, best_lam = -1.0, LAMBDAS[0]
    for lam in LAMBDAS:
        w, b = fit(Fs[:ntune], y[:ntune], lam)
        acc = ((Fs[ntune:] @ w + b > 0).astype(np.float64) == y[ntune:]).mean()
        if acc > best:
            best, best_lam = acc, lam
    w, b = fit(Fs, y, best_lam)
    out = struct.pack("<3i", MAGIC, dcard, Fs.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N — computes the same 21 anomaly features as train.py
 * (double precision) and thresholds the standardized logistic score. Output: one byte per record.
 * Weights format: int32 magic 0x414E4431, int32 d, int32 k; float32 mu[k], sd[k], w[k], b. */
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
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

#define NF 21

static void features(double f[NF], const unsigned char *x, int d) {
    int B = 4, L = d / 4;
    double y[4096];
    for (int i = 0; i < d; i++) y[i] = (double)x[i] * 8.0 / 255.0 - 4.0;
    double bmean[4], bstd[4];
    for (int b = 0; b < B; b++) {
        double m = 0.0;
        for (int i = 0; i < L; i++) m += y[b * L + i];
        m /= L;
        double v = 0.0;
        for (int i = 0; i < L; i++) { double t = y[b * L + i] - m; v += t * t; }
        bmean[b] = m; bstd[b] = sqrt(v / L);
        f[2 * b] = m; f[2 * b + 1] = bstd[b];
    }
    double m = 0.0;
    for (int i = 0; i < d; i++) m += y[i];
    m /= d;
    double v = 0.0;
    for (int i = 0; i < d; i++) { double t = y[i] - m; v += t * t; }
    f[8] = m; f[9] = sqrt(v / d);
    double mx1 = 0.0, s1 = 0.0, s1sq = 0.0, mx2 = 0.0, s2 = 0.0, zc = 0.0, slag = 0.0;
    int c2 = 0, c4 = 0, nd1 = d - 1, nd2 = d - 2;
    for (int i = 0; i < nd1; i++) {
        double dd = y[i + 1] - y[i], a = fabs(dd);
        if (a > mx1) mx1 = a;
        if (a > 2.0) c2++;
        if (a > 4.0) c4++;
        s1 += a; s1sq += dd * dd;
    }
    f[10] = mx1; f[11] = s1 / nd1;
    f[12] = sqrt(s1sq / nd1 - f[11] * f[11]);
    f[13] = (double)c2; f[14] = (double)c4;
    for (int i = 0; i < nd2; i++) {
        double dd = y[i + 2] - 2.0 * y[i + 1] + y[i], a = fabs(dd);
        if (a > mx2) mx2 = a;
        s2 += a;
    }
    f[15] = mx2; f[16] = s2 / nd2;
    double dm[4096];
    for (int i = 0; i < d; i++) dm[i] = y[i] - m;
    for (int i = 0; i < d - 1; i++) if (dm[i + 1] * dm[i] < 0.0) zc += 1.0;
    f[17] = zc;
    for (int i = 0; i < d - 2; i++) slag += fabs(y[i + 2] - y[i]);
    f[18] = slag / (d - 2);
    double mn = bmean[0], mxb = bmean[0], mns = bstd[0], mxs = bstd[0];
    for (int b = 1; b < B; b++) {
        if (bmean[b] < mn) mn = bmean[b];
        if (bmean[b] > mxb) mxb = bmean[b];
        if (bstd[b] < mns) mns = bstd[b];
        if (bstd[b] > mxs) mxs = bstd[b];
    }
    f[19] = mxb - mn;
    f[20] = log(mxs / (mns < 1e-6 ? 1e-6 : mns) + 1e-6);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x44 || wb[2] != 0x4E || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, k;
    memcpy(&d, wb + 4, 4); memcpy(&k, wb + 8, 4);
    if (d < 8 || d % 4 || d > 4096 || k != NF || k < 1 || k > 4096) { fprintf(stderr, "bad weights hdr\n"); return 3; }
    if (nw != 12 + 4L * (3 * (long)k + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + k, *w = sd + k;
    float b; memcpy(&b, w + k, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t kk; const unsigned char *xi = next_rec(x, nx, &pos, &kk);
        if ((int)kk != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, kk, d); return 3; }
        features(f, xi, d);
        double s = b;
        for (int j = 0; j < k; j++) s += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    free(wb); free(x);
    return 0;
}
```