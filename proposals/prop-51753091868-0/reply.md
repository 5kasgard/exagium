```hypothesis
Family: label-anofeat — hand-crafted anomaly features + logistic regression.
The three injected anomaly types (spike, level shift, frequency change) are simple time-domain
events; raw-bytes linear models must learn sinusoid nuisance structure first. We compute ~10
interpretable features per window (max deviation from mean, max/mean absolute first and second
differences for spikes, first-half vs second-half mean and std for level shifts, zero-crossing
counts and their half-to-half change for frequency shifts), z-score them, fit a class-balanced
logistic model with fixed-iteration full-batch gradient descent (fully deterministic), and tune
only the decision threshold on the card's tuning split (last 20% of train.in by file order).
Expected: beats label-linear on dev accuracy at far lower cost (no 64x256 table lookups).
Falsified if dev accuracy <= label-linear's or inference cost is not lower.
```
```python
"""label-anofeat: hand-crafted anomaly features + class-balanced logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, numpy only)
Features per 64-byte window (bytes -> values x = b*8/255 - 4): mean, std, max|x-mean|,
max|d1|, mean|d1|, max|d2|, |mean(2nd half)-mean(1st half)|, std ratio halves,
zero-crossings of (x-mean), |zc(2nd half)-zc(1st half)|.
Weights: int32 magic 0x414E4F31, int32 k; float32 mu[k], sd[k], w[k], b, threshold."""
import json, struct, sys

import numpy as np

MAGIC = 0x414E4F31
ITERS, LR, SEED = 4000, 0.5, 1


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    m = x.mean(axis=1, keepdims=True)
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    h = x.shape[1] // 2
    m1 = x[:, :h].mean(axis=1)
    m2 = x[:, h:].mean(axis=1)
    s1 = x[:, :h].std(axis=1)
    s2 = x[:, h:].std(axis=1)
    zc = ((x - m)[:, 1:] * (x - m)[:, :-1] < 0).sum(axis=1).astype(np.float64)
    z1 = ((x[:, :h] - m1[:, None])[:, 1:] * (x[:, :h] - m1[:, None])[:, :-1] < 0).sum(axis=1)
    z2 = ((x[:, h:] - m2[:, None])[:, 1:] * (x[:, h:] - m2[:, None])[:, :-1] < 0).sum(axis=1)
    F = np.stack([
        m[:, 0], x.std(axis=1), np.abs(x - m).max(axis=1),
        np.abs(d1).max(axis=1), np.abs(d1).mean(axis=1), np.abs(d2).max(axis=1),
        np.abs(m2 - m1), s2 / (s1 + 1e-9),
        zc, np.abs(z2 - z1).astype(np.float64),
    ], axis=1)
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    Z = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    # class-balanced full-batch gradient descent, deterministic
    npos, nneg = y.sum(), len(y) - y.sum()
    wpos = len(y) / (2.0 * max(npos, 1.0))
    wneg = len(y) / (2.0 * max(nneg, 1.0))
    sw = np.where(y > 0.5, wpos, wneg)
    w = np.zeros(Z.shape[1])
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-Z @ w))
        g = Z.T @ (sw * (p - y)) / sw.sum()
        w -= LR * g
    # tune decision threshold on tuning split = last 20% of train rows (file order)
    n = len(y)
    tune = Z[int(n * 0.8):]
    yt = y[int(n * 0.8):]
    sc = tune @ w
    order = np.argsort(sc)
    ys = yt[order]
    cump = np.cumsum(ys)           # positives if threshold above this score
    total_p = cump[-1]
    n_t = len(ys)
    # accuracy for cut between sorted position j and j+1: below -> predict 0
    correct = (n_t - cump) + (total_p - cump)  # TN + TP at each cut
    best_j = int(np.argmax(correct))
    thr = 0.5 * (sc[order[best_j]] + sc[order[min(best_j + 1, n_t - 1)]])
    k = F.shape[1]
    out = struct.pack("<2i", MAGIC, k)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:k].astype("<f4").tobytes()
    out += struct.pack("<2f", w[k], float(thr))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x414E4F31, int32 k; float32 mu[k], sd[k], w[k], b, thr.
 * Output per record: one byte, 1 if z-scored feature score > thr else 0. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || *(int32_t *)wb != 0x414E4F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t k = *(int32_t *)(wb + 4);
    if (k < 1 || k > 1024 || nw != 8 + 4L * (2 * k + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + k, *w = sd + k;
    float bias = w[k], thr = w[k + 1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *r = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }
        double v[64], m = 0.0;
        for (int j = 0; j < 64; j++) { v[j] = r[j] * (8.0 / 255.0) - 4.0; m += v[j]; }
        m /= 64.0;
        double var = 0.0, maxdev = 0.0, maxd1 = 0.0, sumd1 = 0.0, maxd2 = 0.0;
        for (int j = 0; j < 64; j++) { double e = v[j] - m; var += e * e; if (fabs(e) > maxdev) maxdev = fabs(e); }
        var /= 64.0;
        for (int j = 0; j < 63; j++) { double d = fabs(v[j + 1] - v[j]); if (d > maxd1) maxd1 = d; sumd1 += d; }
        for (int j = 0; j < 62; j++) { double d = fabs(v[j + 2] - 2.0 * v[j + 1] + v[j]); if (d > maxd2) maxd2 = d; }
        double m1 = 0, m2 = 0, s1 = 0, s2 = 0;
        for (int j = 0; j < 32; j++) m1 += v[j];
        for (int j = 32; j < 64; j++) m2 += v[j];
        m1 /= 32.0; m2 /= 32.0;
        for (int j = 0; j < 32; j++) { s1 += (v[j] - m1) * (v[j] - m1); s2 += (v[j + 32] - m2) * (v[j + 32] - m2); }
        s1 = sqrt(s1 / 32.0); s2 = sqrt(s2 / 32.0);
        int zc = 0, z1 = 0, z2 = 0;
        for (int j = 0; j < 63; j++) if ((v[j] - m) * (v[j + 1] - m) < 0) zc++;
        for (int j = 0; j < 31; j++) { if ((v[j] - m1) * (v[j + 1] - m1) < 0) z1++; if ((v[j + 32] - m2) * (v[j + 33] - m2) < 0) z2++; }
        double f[10] = {m, sqrt(var), maxdev, maxd1, sumd1 / 63.0, maxd2, fabs(m2 - m1),
                        s2 / (s1 + 1e-9), (double)zc, (double)abs(z2 - z1)};
        double s = bias;
        for (int j = 0; j < k && j < 10; j++) s += w[j] * ((f[j] - mu[j]) / (sd[j] + 1e-9f));
        out1 = (s > (double)thr) ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```