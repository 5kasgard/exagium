```hypothesis
Family: label-featann — a handcrafted feature extractor + L2-regularized logistic head ("anomaly feature detector").
The three anomaly types in the card have strong, known scalar signatures that per-byte table models must
re-discover from 4000 examples: spikes show in max |2nd difference| and max |x-mean|; level shifts show in
max/mean |1st difference| and the half-window mean gap; frequency changes show in half-window lag-1
autocorrelation and per-frequency half-vs-half spectral power ratios. 17 cheap features over 64 samples,
standardized, trained with deterministic full-batch Adam; the decision threshold is tuned on the card's
tuning split (last 20% of train.in) to handle the ~9.5% positive rate, then the model is retrained on all
of train. Cost: O(d) per item, far below any learned-table family. If dev accuracy is not above
label-linear (and not clearly above the 0.895 majority floor), the signature features do not transfer and
the family fails.
```

```python
"""label-featann: handcrafted anomaly features + deterministic logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single thread)
Features (double precision, on z = byte*8/255 - 4): mean, std, max|x-mean|, max|d1|, mean|d1|,
max|d2|, |mean(half2)-mean(half1)|, log(std2/std1), lag-1 autocorr, half-vs-half log spectral
power ratio for k=1..4, whole-window |X_k|/n for k=1..4. Weights file: int32 magic 0x46454131,
F, C=2; float32 mu[F], sd[F], w[F], b, thr."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x46454131
ITERS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = X.shape
    m = X.mean(1)
    s = X.std(1)
    dm = np.abs(X - m[:, None]).max(1)
    d1 = np.diff(X, axis=1)
    f3 = np.abs(d1).max(1)
    f4 = np.abs(d1).mean(1)
    d2 = np.diff(X, 2, axis=1)
    f5 = np.abs(d2).max(1)
    h = d // 2
    f6 = np.abs(X[:, h:].mean(1) - X[:, :h].mean(1))
    s1 = X[:, :h].std(1)
    s2 = X[:, h:].std(1)
    f7 = np.log((s2 + 1e-3) / (s1 + 1e-3))
    xc = X - m[:, None]
    den = (xc * xc).sum(1)
    f8 = (xc[:, :-1] * xc[:, 1:]).sum(1) / np.maximum(den, 1e-9)
    F = [m, s, dm, f3, f4, f5, f6, f7, f8]
    ang_h = -2.0 * np.pi * np.arange(h) / h
    ch, sh = np.cos(ang_h), np.sin(ang_h)
    for k in range(1, 5):
        a1 = xc[:, :h] @ ch / h
        b1 = xc[:, :h] @ sh / h
        a2 = xc[:, h:] @ ch / h
        b2 = xc[:, h:] @ sh / h
        p1 = a1 * a1 + b1 * b1
        p2 = a2 * a2 + b2 * b2
        F.append(np.log((p2 + 1e-6) / (p1 + 1e-6)))
    ang = -2.0 * np.pi * np.arange(d) / d
    c, sn = np.cos(ang), np.sin(ang)
    for k in range(1, 5):
        a = xc @ c / d
        b = xc @ sn / d
        F.append(np.hypot(a, b))
    return np.stack(F, axis=1)


def fit(Xf, y):
    mu = Xf.mean(0)
    sd = np.maximum(Xf.std(0), 1e-8)
    Z = (Xf - mu) / sd
    w = np.zeros(Z.shape[1])
    b = 0.0
    mw, vw = np.zeros_like(w), np.zeros_like(w)
    mb, vb = 0.0, 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / len(y) + L2 * w
        gb = (p - y).mean()
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return mu, sd, w, b


def pick_thr(scores, labels):
    order = np.argsort(scores, kind="stable")
    s_sorted = scores[order]
    y_sorted = labels[order]
    cands = [s_sorted[0] - 1e-6]
    for i in range(1, len(s_sorted)):
        if s_sorted[i] > s_sorted[i - 1]:
            cands.append((s_sorted[i] + s_sorted[i - 1]) / 2.0)
    cands.append(s_sorted[-1] + 1e-6)
    best_t, best_acc = cands[0], -1.0
    for t in cands:
        pred = (scores > t).astype(np.int64)
        acc = float((pred == labels).mean())
        if acc > best_acc:
            best_acc, best_t = acc, t
    return best_t


def main():
    json.load(open(sys.argv[1]))  # card (bytes fixed at 64 here; features adapt to record length)
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    n_tune = n - (4 * n) // 5
    tune = np.arange(n - n_tune, n)

    Xf = features(X)
    # settings (threshold) chosen on the tuning split only
    mu0, sd0, w0, b0 = fit(Xf[:n - n_tune], y[:n - n_tune])
    sc_tune = ((Xf[tune] - mu0) / sd0) @ w0 + b0
    thr = pick_thr(sc_tune, y[tune])

    # final fit on all of train with the chosen settings
    mu, sd, w, b = fit(Xf, y)
    out = struct.pack("<3i", MAGIC, Xf.shape[1], 2)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<2f", b, thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featann inference: ./infer weights.bin in.rec N
 * Recomputes the 17 handcrafted features per record, standardizes, applies the logistic head,
 * outputs one byte per record: 1 if score > thr else 0. Weights format: see train.py. */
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

#define NF 17

static void features(const unsigned char *b, int d, double *f) {
    double *z = malloc(sizeof(double) * (size_t)d);
    double m = 0.0;
    for (int i = 0; i < d; i++) { z[i] = b[i] * (8.0 / 255.0) - 4.0; m += z[i]; }
    m /= d;
    double v = 0.0, dm = 0.0;
    for (int i = 0; i < d; i++) { double e = z[i] - m; v += e * e; if (fabs(e) > dm) dm = fabs(e); }
    double sd = sqrt(v / d);
    double f3 = 0.0, f4 = 0.0, f5 = 0.0;
    for (int i = 0; i + 1 < d; i++) {
        double a = fabs(z[i + 1] - z[i]);
        if (a > f3) f3 = a;
        f4 += a;
    }
    f4 /= (d > 1) ? d - 1 : 1;
    for (int i = 0; i + 2 < d; i++) {
        double a = fabs(z[i + 2] - 2.0 * z[i + 1] + z[i]);
        if (a > f5) f5 = a;
    }
    int h = d / 2;
    double m1 = 0.0, m2 = 0.0, v1 = 0.0, v2 = 0.0;
    for (int i = 0; i < h; i++) m1 += z[i];
    for (int i = h; i < d; i++) m2 += z[i];
    m1 /= h; m2 /= (d - h);
    for (int i = 0; i < h; i++) { double e = z[i] - m1; v1 += e * e; }
    for (int i = h; i < d; i++) { double e = z[i] - m2; v2 += e * e; }
    double s1 = sqrt(v1 / h), s2 = sqrt(v2 / (d - h));
    double num = 0.0;
    for (int i = 0; i + 1 < d; i++) num += (z[i] - m) * (z[i + 1] - m);
    double f8 = num / (v > 1e-9 ? v : 1e-9);
    f[0] = m; f[1] = sd; f[2] = dm; f[3] = f3; f[4] = f4; f[5] = f5;
    f[6] = fabs(m2 - m1); f[7] = log((s2 + 1e-3) / (s1 + 1e-3)); f[8] = f8;
    for (int k = 1; k <= 4; k++) {
        double a1 = 0, b1 = 0, a2 = 0, b2 = 0;
        for (int i = 0; i < h; i++) {
            double ang = -2.0 * M_PI * k * i / h;
            a1 += (z[i] - m) * cos(ang); b1 += (z[i] - m) * sin(ang);
        }
        for (int i = h; i < d; i++) {
            double ang = -2.0 * M_PI * k * (i - h) / h;
            a2 += (z[i] - m) * cos(ang); b2 += (z[i] - m) * sin(ang);
        }
        double p1 = (a1 * a1 + b1 * b1) / h, p2 = (a2 * a2 + b2 * b2) / (d - h);
        f[8 + k] = log((p2 + 1e-6) / (p1 + 1e-6));
    }
    for (int k = 1; k <= 4; k++) {
        double a = 0, bb = 0;
        for (int i = 0; i < d; i++) {
            double ang = -2.0 * M_PI * k * i / d;
            a += (z[i] - m) * cos(ang); bb += (z[i] - m) * sin(ang);
        }
        a /= d; bb /= d;
        f[12 + k] = sqrt(a * a + bb * bb);
    }
    free(z);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x46454131 || F != NF || C != 2 || nw != 12 + 4L * (3 * F + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *w = sd + F;
    float bf, thrf;
    memcpy(&bf, w + F, 4); memcpy(&thrf, w + F + 1, 4);
    double b = bf, thr = thrf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * NF);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 8) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        features(xi, (int)k, f);
        double s = b;
        for (int j = 0; j < F; j++) s += w[j] * (f[j] - mu[j]) / sd[j];
        unsigned char out = (s > thr) ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```