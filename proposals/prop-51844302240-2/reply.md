```hypothesis
Family: label-maha — a diagonal Mahalanobis-energy anomaly scorer, distilled into lookup-table weights.
Idea: normal windows are smooth quantized sinusoids, so per-position z-scores of the raw bytes and of
first differences should be small for class 0 and large for the three injected anomaly types (spike and
level shift show up in raw energy, frequency change in difference energy). Train = fit per-position mean/sd
on all of train.in (Gaussian null model, closed form, deterministic, ~instant); the one hyperparameter,
the energy threshold, is tuned only on the last 20% of train.in by maximizing accuracy, then stats are
refit on all of train. Weights are just mu/sd tables plus the threshold, so infer is ~128 float lookups
and adds per item — far cheaper than label-linear's dot products, and it should beat a discriminatively
trained linear model because the anomaly class is rare (10%) and its structure is exactly an outlier
under the null. Failure mode: if dev accuracy <= label-linear's or the majority floor margin, the
energy statistic does not separate the anomaly types and the family should be dropped.
```

```python
"""label-maha: diagonal Mahalanobis-energy anomaly scorer for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Null model: per-position mean/sd of raw bytes and of first differences, fit on all training rows.
The single setting (energy threshold) is chosen on the tuning split (last 20% of train.in, file
order), then statistics are refit on all of train.in. Weights format (MAGIC_MAHA = 0x4D414831):
int32 magic, d, F(=2 groups), C(=2); float32 mu_raw[d], sd_raw[d], mu_df[d], sd_df[d], thr."""
import json, struct, sys

import numpy as np

MAGIC = 0x4D414831


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def energy(X, mu_r, sd_r, mu_f, sd_f):
    z = (X - mu_r) / sd_r
    df = np.diff(X.astype(np.float64), axis=1, prepend=X[:, :1])
    zf = (df - mu_f) / sd_f
    return (z * z).sum(1) + (zf * zf).sum(1)


def fit(X):
    mu_r, sd_r = X.mean(0), X.std(0)
    sd_r = np.where(sd_r > 1e-12, sd_r, 1.0)
    df = np.diff(X.astype(np.float64), axis=1, prepend=X[:, :1])
    mu_f, sd_f = df.mean(0), df.std(0)
    sd_f = np.where(sd_f > 1e-12, sd_f, 1.0)
    return mu_r, sd_r, mu_f, sd_f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    cut = (n * 4) // 5  # tuning split: last 20%, file order

    # 1. choose the threshold on the tuning split only, using stats fit on the non-tuning part
    mu_r, sd_r, mu_f, sd_f = fit(X[:cut])
    e_t = energy(X[cut:], mu_r, sd_r, mu_f, sd_f)
    y_t = y[cut:]
    cands = np.unique(e_t)
    mids = np.concatenate([(cands[:-1] + cands[1:]) / 2.0, [cands[-1] + 1.0]])
    best_thr, best_acc = mids[0], -1.0
    for thr in mids:
        pred = (e_t > thr).astype(np.int64)
        acc = float((pred == y_t).mean())
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    thr = best_thr

    # 2. refit the null model on all of train.in, keep the tuned threshold
    mu_r, sd_r, mu_f, sd_f = fit(X)

    out = struct.pack("<4i", MAGIC, d, 2, 2)
    out += mu_r.astype("<f4").tobytes() + sd_r.astype("<f4").tobytes()
    out += mu_f.astype("<f4").tobytes() + sd_f.astype("<f4").tobytes()
    out += struct.pack("<f", thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-maha infer: ./infer weights.bin in.rec N
 * Score = sum_j ((x_j - mu_raw_j)/sd_raw_j)^2 + sum_j ((dx_j - mu_df_j)/sd_df_j)^2,
 * dx_j = x_j - x_{j-1} (dx_0 = 0). Class = score > thr. Weights format: see train.py. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4D414831) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1];
    if (d < 1 || nw != 16 + 4L * (4L * d + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu_r = (const float *)(hd + 4), *sd_r = mu_r + d;
    const float *mu_f = sd_r + d, *sd_f = mu_f + d;
    float thr;
    memcpy(&thr, sd_f + d, sizeof(float));

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double e = 0.0;
        float prev = (float)xi[0];
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            float z = (v - mu_r[j]) / sd_r[j];
            float dv = j ? v - prev : 0.0f;
            float zf = (dv - mu_f[j]) / sd_f[j];
            e += (double)z * z + (double)zf * zf;
            prev = v;
        }
        unsigned char cls = e > (double)thr ? 1 : 0;
        unsigned char rec[1] = {cls};
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```