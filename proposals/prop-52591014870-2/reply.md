```hypothesis
Family "label-resid": a temporal-residual feature logistic model. Instead of letting a per-byte
table model rediscover time structure, we compute explicit temporal features per window: z-scored
samples, first differences, second differences, plus six pooled stats (max/mean |d1|, |d2|, and of
the detrended residual v - 3-tap smoothed v). Spikes produce huge second differences, level shifts
shift d1 for a stretch, and frequency changes raise smoothed-residual energy — all linearly
separable signals a raw byte table (label-linear) cannot represent, since its weights are tied
per byte position value with no temporal context. Trained with class-balanced L2 logistic
regression (Adam, full batch, fixed steps) on all of train. Failure mode: if anomalies are
recoverable only by interactions the handcrafted features miss, dev accuracy will not beat
label-linear's; we expect >92% vs the ~90% majority floor.
```

```python
"""label-resid: temporal-residual features + class-balanced L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, numpy only)
weights.bin: int32 magic 0x31534552, d, nf, 0; float32 byte_mean, byte_sd,
chan_mean[3], chan_sd[3], summ_mean[6], summ_sd[6], w[nf], bias."""
import json, struct, sys
import numpy as np

SEED = 1
STEPS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(raw, bmean=127.5, bsd=64.0, ch_m=None, ch_s=None, su_m=None, su_s=None):
    raw = np.asarray(raw, dtype=np.float64)
    v = (raw - bmean) / bsd
    d1 = np.zeros_like(v); d1[1:] = v[1:] - v[:-1]
    d2 = np.zeros_like(v); d2[2:] = v[2:] - 2 * v[1:-1] + v[:-2]
    s = np.empty_like(v)
    s[0] = 0.5 * v[0] + 0.5 * v[1]
    s[-1] = 0.5 * v[-2] + 0.5 * v[-1]
    s[1:-1] = 0.25 * v[:-2] + 0.5 * v[1:-1] + 0.25 * v[2:]
    r = v - s
    summ = np.array([np.abs(d1).max(), np.abs(d1).mean(), np.abs(d2).max(),
                     np.abs(d2).mean(), np.abs(r).max(), np.abs(r).mean()])
    f = np.concatenate([v, d1, d2, summ])
    if ch_m is not None:
        f[:192] = (f[:192] - ch_m) / ch_s
        f[192:] = (f[192:] - su_m) / su_s
    return f


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    bmean, bsd = X.mean(), X.std() or 1.0
    F = np.stack([features(row, bmean, bsd) for row in X])  # slow-ish but fine
    ch_m, ch_s = F[:, :192].mean(0), F[:, :192].std(0); ch_s[ch_s == 0] = 1.0
    su_m, su_s = F[:, 192:].mean(0), F[:, 192:].std(0); su_s[su_s == 0] = 1.0
    F[:, :192] = (F[:, :192] - ch_m) / ch_s
    F[:, 192:] = (F[:, 192:] - su_m) / su_s
    pos = y.sum(); neg = n - pos
    w1 = 0.5 * n / max(pos, 1.0); w0 = 0.5 * n / max(neg, 1.0)
    wgt = np.where(y > 0.5, w1, w0)[:, None]
    rng = np.random.default_rng(SEED)
    w = np.zeros((F.shape[1], 1)); b = 0.0
    m = np.zeros_like(w); vv = np.zeros_like(w); mb = vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(F @ w + b)))
        g = wgt * (p - y[:, None]) / n
        gw = F.T @ g + L2 * w
        gb = g.sum()
        m = 0.9 * m + 0.1 * gw; vv = 0.999 * vv + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    nf = F.shape[1]
    out = struct.pack("<4i", 0x31534552, d, nf, 0)
    out += struct.pack("<dd", bmean, bsd)
    out += np.concatenate([ch_m, ch_s, su_m, su_s]).astype("<f8").tobytes()
    out += w[:, 0].astype("<f8").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N — temporal-residual features + logistic. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "RES1", 4)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = ((int32_t *)wb)[1], nf = ((int32_t *)wb)[2];
    if (d < 3 || nf != 3 * d + 6) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 16 + 8 * (size_t)(2 + 12 + nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *W = (const double *)(wb + 16);
    double bmean = W[0], bsd = W[1];
    const double *ch_m = W + 2, *ch_s = W + 2 + 3 * d, *su_m = W + 2 + 6 * d, *su_s = W + 2 + 6 * d + 6;
    const double *lw = W + 2 + 6 * d + 12, bias = W[2 + 6 * d + 12 + nf];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * d), *d1 = malloc(sizeof(double) * d),
           *d2 = malloc(sizeof(double) * d), *sm = malloc(sizeof(double) * d);
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos+1] << 8 | x[pos+2] << 16 | (uint32_t)x[pos+3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int32_t)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        const unsigned char *b = x + pos + 4; pos += 4 + k;
        for (int j = 0; j < d; j++) v[j] = ((double)b[j] - bmean) / bsd;
        d1[0] = 0.0; for (int j = 1; j < d; j++) d1[j] = v[j] - v[j-1];
        d2[0] = d2[1] = 0.0;
        for (int j = 2; j < d; j++) d2[j] = v[j] - 2.0 * v[j-1] + v[j-2];
        sm[0] = 0.5 * v[0] + 0.5 * v[1];
        sm[d-1] = 0.5 * v[d-2] + 0.5 * v[d-1];
        for (int j = 1; j < d - 1; j++) sm[j] = 0.25 * v[j-1] + 0.5 * v[j] + 0.25 * v[j+1];
        double s[6] = {0, 0, 0, 0, 0, 0};
        for (int j = 0; j < d; j++) {
            double a1 = fabs(d1[j]), a2 = fabs(d2[j]), ar = fabs(v[j] - sm[j]);
            if (a1 > s[0]) s[0] = a1; s[1] += a1;
            if (a2 > s[2]) s[2] = a2; s[3] += a2;
            if (ar > s[4]) s[4] = ar; s[5] += ar;
        }
        s[1] /= d; s[3] /= d; s[5] /= d;
        double z = bias;
        for (int j = 0; j < d; j++) z += lw[j] * ((v[j] - ch_m[j]) / ch_s[j]);
        for (int j = 0; j < d; j++) z += lw[d + j] * ((d1[j] - ch_m[d + j]) / ch_s[d + j]);
        for (int j = 0; j < d; j++) z += lw[2*d + j] * ((d2[j] - ch_m[2*d + j]) / ch_s[2*d + j]);
        for (int j = 0; j < 6; j++) z += lw[3*d + j] * ((s[j] - su_m[j]) / su_s[j]);
        unsigned char out = z > 0.0 ? 1 : 0;
        unsigned char rec[1] = {out};
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout); fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```