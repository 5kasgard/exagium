```hypothesis
label-ar2: model each normal window as an AR(2) recurrence x[t] ≈ a1·x[t-1] + a2·x[t-2]; score = max(max normalised residual, normalised level shift), with the threshold chosen on train's last 20% (tuning split) to maximise accuracy. Spikes and frequency changes break the recurrence; level shifts move the mean. Should meet or beat label-linear dev accuracy at a small fraction of the per-item cost; it fails if dev accuracy is not clearly above the majority baseline or is worse than label-linear.
```

```python
"""label-ar2: autoregressive order-2 residual anomaly detector.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, single thread)
Normal windows are modelled as x[t] ~ a1*x[t-1] + a2*x[t-2] (least squares on normal rows).
Score = max(max_t |resid_t|/sigma_r, |window_mean - mu_mean|/sigma_mean); the threshold is
chosen on the last 20% of train.in (tuning split, file order) to maximise accuracy, then
parameters are refit on all of train.in."""
import json
import struct
import sys

import numpy as np

MAGIC = 0x41523200


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        if i + 4 > len(data):
            raise ValueError("truncated record length")
        k = struct.unpack_from("<I", data, i)[0]
        if i + 4 + k > len(data):
            raise ValueError("truncated record body")
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit_ar2(Xn):
    target = Xn[:, 2:].reshape(-1)
    c1 = Xn[:, 1:-1].reshape(-1)
    c2 = Xn[:, :-2].reshape(-1)
    A = np.stack([c1, c2], axis=1)
    G = A.T @ A
    G[0, 0] += 1e-6
    G[1, 1] += 1e-6
    return np.linalg.solve(G, A.T @ target)


def residuals(Xm, a1, a2):
    return Xm[:, 2:] - (a1 * Xm[:, 1:-1] + a2 * Xm[:, :-2])


def main():
    card = json.load(open(sys.argv[1]))
    d = int(card["input"]["bytes"])
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    n_tune = n // 5
    if n_tune:
        Xtr, ytr = X[:-n_tune], y[:-n_tune]
        Xtu, ytu = X[-n_tune:], y[-n_tune:]
    else:
        Xtr, ytr = X, y
        Xtu, ytu = X[:0], y[:0]

    normal = X[y == 0]
    if normal.shape[0] == 0:
        normal = X
    a1, a2 = fit_ar2(normal)
    res = residuals(normal, a1, a2).reshape(-1)
    sigma_r = float(np.std(res))
    if not np.isfinite(sigma_r) or sigma_r <= 0.0:
        sigma_r = 1.0
    means = normal.mean(axis=1)
    mu_mean = float(means.mean())
    sigma_mean = float(means.std())
    if not np.isfinite(sigma_mean) or sigma_mean <= 0.0:
        sigma_mean = 1.0

    def scores(Xm):
        r = residuals(Xm, a1, a2)
        resid = np.max(np.abs(r) / sigma_r, axis=1)
        level = np.abs(Xm.mean(axis=1) - mu_mean) / sigma_mean
        return np.maximum(resid, level)

    best_thr, best_acc = 0.0, -1.0
    if Xtu.shape[0]:
        stu = scores(Xtu)
        order = np.argsort(stu, kind="mergesort")
        ss = stu[order]
        cands = [ss[0] - 1.0]
        for i in range(ss.shape[0] - 1):
            if ss[i + 1] > ss[i]:
                cands.append(0.5 * (ss[i] + ss[i + 1]))
        cands.append(ss[-1] + 1.0)
        for thr in cands:
            pred = (stu > thr).astype(np.int64)
            acc = float(np.mean(pred == ytu))
            if acc > best_acc:
                best_acc = acc
                best_thr = thr

    out = struct.pack("<2i", MAGIC, d)
    out += struct.pack("<6f", float(a1), float(a2), mu_mean, sigma_mean, sigma_r, best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ar2: autoregressive order-2 residual anomaly detector: ./infer weights.bin in.rec N
 * Weights (32 bytes, little-endian): int32 magic 0x41523200, int32 d,
 * float a1, a2, mu_mean, sigma_mean, sigma_r, threshold.
 * Output: one byte class index per input record (1 = anomaly if score > threshold). */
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
    if (*n && fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | ((uint32_t)buf[*pos + 1] << 8) |
                 ((uint32_t)buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + (long)k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {(unsigned char)(k & 255), (unsigned char)((k >> 8) & 255),
                          (unsigned char)((k >> 16) & 255), (unsigned char)((k >> 24) & 255)};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = (uint32_t)wb[0] | ((uint32_t)wb[1] << 8) |
                     ((uint32_t)wb[2] << 16) | ((uint32_t)wb[3] << 24);
    int32_t d = (int32_t)((uint32_t)wb[4] | ((uint32_t)wb[5] << 8) |
                          ((uint32_t)wb[6] << 16) | ((uint32_t)wb[7] << 24));
    if (magic != 0x41523200u) { fprintf(stderr, "bad weights\n"); return 3; }
    if (d < 1 || d > 4096 || nw != 8L + 6L * 4L) { fprintf(stderr, "bad weights size\n"); return 3; }
    float a1, a2, mu_mean, sigma_mean, sigma_r, thr;
    memcpy(&a1, wb + 8, 4);
    memcpy(&a2, wb + 12, 4);
    memcpy(&mu_mean, wb + 16, 4);
    memcpy(&sigma_mean, wb + 20, 4);
    memcpy(&sigma_r, wb + 24, 4);
    memcpy(&thr, wb + 28, 4);
    double da1 = (double)a1, da2 = (double)a2;
    double dmu = (double)mu_mean, dsm = (double)sigma_mean;
    double dsr = (double)sigma_r, dthr = (double)thr;
    if (dsm <= 0.0) dsm = 1.0;
    if (dsr <= 0.0) dsr = 1.0;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mean = 0.0;
        for (int j = 0; j < d; j++) mean += (double)xi[j];
        mean /= (double)d;
        double level = fabs(mean - dmu) / dsm;
        double resid = 0.0;
        for (int t = 2; t < d; t++) {
            double r = (double)xi[t] - da1 * (double)xi[t - 1] - da2 * (double)xi[t - 2];
            double s = fabs(r) / dsr;
            if (s > resid) resid = s;
        }
        double score = level > resid ? level : resid;
        unsigned char out = (score > dthr) ? (unsigned char)1 : (unsigned char)0;
        put_rec(stdout, &out, 1u);
    }
    free(x);
    free(wb);
    return 0;
}
```