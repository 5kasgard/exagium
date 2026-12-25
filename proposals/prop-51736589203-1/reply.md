```hypothesis
Family: label-sigfeat — a handcrafted signal-feature + logistic-regression classifier for the anomaly task.
The three injected anomaly types each leave a simple scalar trace in a 64-sample window: spikes show up as extreme
first differences and large residuals from a 5-point moving average; level shifts show as a big mean(last half) -
mean(first half); frequency changes show as changes in half-window sd, roughness, and lag-1 autocorrelation.
Thirteen such scale-aware features (all computed in double, identically in train and infer) fed to a small
softmax classifier should separate the classes far better than a per-byte linear table, which must learn these
statistics implicitly. A bias-threshold sweep on the card's tuning split (last 20% of train.in) handles the 10/90
class imbalance. Cost per item is ~13 scalar passes over 64 bytes, likely cheaper than the 64x256 table lookups.
Falsification: if dev accuracy of this family is <= the label-linear baseline (or requires >20 min / fails
reproducibility), the feature set does not capture the anomaly modes and the family should be dropped.
```

```python
"""label-sigfeat: handcrafted signal features + softmax for the anomaly window task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Thirteen scale-aware features per 64-byte window (decoded x*8/255-4, double precision):
max/last diff, min diff, max|diff|, half-mean shift, sd, sd2-sd1, max|x-5pt MA|, mean|diff|,
first/second-half roughness, lag-1 autocorr of each half, range. z-scored by training stats,
softmax (2 classes) trained with Adam minibatch 64. Additive bias on class 1 chosen on the
tuning split (last 20% of train.in, file order), then final model trained on all of train.
Weights format: int32 magic 0x31544653 ("SFT1"), NF, C; float32 mu[NF], sd[NF], W[NF][C], b[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 200
NF, C = 13, 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = v.shape[0]
    F = np.empty((n, NF), np.float64)
    d1 = np.diff(v, axis=1)                      # 63 cols, d1[:, i] = v[i+1]-v[i]
    F[:, 0] = d1.max(1)
    F[:, 1] = d1.min(1)
    F[:, 2] = np.abs(d1).max(1)
    F[:, 3] = v[:, 32:].mean(1) - v[:, :32].mean(1)
    m = v.mean(1)
    F[:, 4] = np.sqrt(((v - m[:, None]) ** 2).mean(1))
    m1, m2 = v[:, :32].mean(1), v[:, 32:].mean(1)
    s1 = np.sqrt(((v[:, :32] - m1[:, None]) ** 2).mean(1))
    s2 = np.sqrt(((v[:, 32:] - m2[:, None]) ** 2).mean(1))
    F[:, 5] = s2 - s1
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(v, axis=1)], axis=1)
    sm = np.empty_like(v)
    for i in range(64):
        a, b = max(0, i - 2), min(63, i + 2)
        sm[:, i] = (cs[:, b + 1] - cs[:, a]) / (b - a + 1)
    F[:, 6] = np.abs(v - sm).max(1)
    F[:, 7] = np.abs(d1).sum(1)
    F[:, 8] = np.abs(d1[:, :31]).mean(1)
    F[:, 9] = np.abs(d1[:, 32:]).mean(1)
    F[:, 10] = ((v[:, :31] - m1[:, None]) * (v[:, 1:32] - m1[:, None])).mean(1) / (s1 * s1 + 1e-12)
    F[:, 11] = ((v[:, 32:63] - m2[:, None]) * (v[:, 33:] - m2[:, None])).mean(1) / (s2 * s2 + 1e-12)
    F[:, 12] = v.max(1) - v.min(1)
    return F


def train_logreg(Fn, y, rng):
    n, k = Fn.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Fn[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T.astype(np.float32) @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mm, vv = state[i]
                mm *= 0.9; mm += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Fn = ((F - mu) / sd).astype(np.float32)
    n = len(y)
    cut = n - n // 5  # tuning split: last 20%, file order
    rng = np.random.default_rng(SEED)
    Wa, ba = train_logreg(Fn[:cut], y[:cut], rng)
    # choose class-1 bias delta on the tuning split only (largest accuracy, ties -> smallest delta)
    scores = Fn[cut:] @ Wa + ba
    best_d, best_acc = 0.0, -1.0
    for d in np.arange(-1.5, 1.5001, 0.05):
        pred = (scores[:, 1] + d > scores[:, 0]).astype(np.int64)
        acc = (pred == y[cut:]).mean()
        if acc > best_acc:
            best_acc, best_d = acc, float(d)
    W, b = train_logreg(Fn, y, rng)  # final model on all of train
    b = b.copy()
    b[1] += np.float32(best_d)
    out = struct.pack("<3i", 0x31544653, NF, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Reads weights from train.py (magic "SFT1": NF features, C=2 classes), recomputes the same
 * thirteen signal features per 64-byte window in double precision, z-scores them, takes the
 * softmax argmax (first max wins), writes N one-byte output records (4-byte LE length + byte). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 13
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x31544653) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2];
    if (nf != NF || C != 2 || nw != 12 + 4L * (2 * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + nf;
    const float *W = sd + nf;
    const float *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[D], sm[D], cs[D + 1];
    double F[NF];
    unsigned char ob[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int j = 0; j < D; j++) v[j] = xi[j] * (8.0 / 255.0) - 4.0;
        double m = 0.0; for (int j = 0; j < D; j++) m += v[j]; m /= D;
        double var = 0.0; for (int j = 0; j < D; j++) var += (v[j] - m) * (v[j] - m); var /= D;
        double s = sqrt(var);
        double m1 = 0.0, m2 = 0.0, v1 = 0.0, v2 = 0.0;
        for (int j = 0; j < 32; j++) { m1 += v[j]; v1 += v[j] * v[j]; }
        for (int j = 32; j < 64; j++) { m2 += v[j]; v2 += v[j] * v[j]; }
        m1 /= 32.0; m2 /= 32.0;
        double s1 = sqrt(v1 / 32.0 - m1 * m1);
        double s2 = sqrt(v2 / 32.0 - m2 * m2);
        double dmax = -1e300, dmin = 1e300, admax = 0.0, adsum = 0.0, r1 = 0.0, r2 = 0.0;
        for (int j = 0; j < 63; j++) {
            double d = v[j + 1] - v[j];
            if (d > dmax) dmax = d;
            if (d < dmin) dmin = d;
            double ad = fabs(d);
            if (ad > admax) admax = ad;
            adsum += ad;
            if (j < 31) r1 += ad; else r2 += ad;
        }
        double vmax = v[0], vmin = v[0];
        for (int j = 1; j < D; j++) { if (v[j] > vmax) vmax = v[j]; if (v[j] < vmin) vmin = v[j]; }
        cs[0] = 0.0;
        for (int j = 0; j < D; j++) cs[j + 1] = cs[j] + v[j];
        double residmax = 0.0;
        for (int j = 0; j < D; j++) {
            int a = j >= 2 ? j - 2 : 0, bb = j <= 61 ? j + 2 : 63;
            sm[j] = (cs[bb + 1] - cs[a]) / (double)(bb - a + 1);
            double r = fabs(v[j] - sm[j]);
            if (r > residmax) residmax = r;
        }
        double ac1 = 0.0, ac2 = 0.0;
        for (int j = 0; j < 31; j++) ac1 += (v[j] - m1) * (v[j + 1] - m1);
        ac1 /= 31.0 * (s1 * s1 + 1e-12);
        for (int j = 32; j < 63; j++) ac2 += (v[j] - m2) * (v[j + 1] - m2);
        ac2 /= 31.0 * (s2 * s2 + 1e-12);
        F[0] = dmax; F[1] = dmin; F[2] = admax; F[3] = m2 - m1; F[4] = s;
        F[5] = s2 - s1; F[6] = residmax; F[7] = adsum; F[8] = r1 / 31.0; F[9] = r2 / 31.0;
        F[10] = ac1; F[11] = ac2; F[12] = vmax - vmin;
        double sc[2] = {b[0], b[1]};
        for (int j = 0; j < NF; j++) {
            double sdj = sd[j] != 0.0f ? (double)sd[j] : 1.0;
            double z = (F[j] - (double)mu[j]) / sdj;
            sc[0] += (double)W[j * 2 + 0] * z;
            sc[1] += (double)W[j * 2 + 1] * z;
        }
        unsigned char best = 0;
        if (sc[1] > sc[0]) best = 1;
        ob[0] = best;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```