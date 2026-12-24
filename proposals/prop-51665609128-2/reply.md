```hypothesis
Family: label-handfeat — a hand-crafted temporal-feature logistic detector. The task is per-window anomaly
detection on random noisy sinusoids, so absolute byte position carries little signal (which limits table/linear
families over raw bytes). Instead each window is reduced to 7 interpretable statistics of the dequantized
series (max/mean |second difference| for spikes and frequency changes, max |first difference|, std, front-vs-back
mean shifts for level shifts, first-difference sign-change count for frequency changes, range). A
class-balanced logistic regression is trained deterministically in numpy; the decision threshold is tuned only
on the last 20% of train.in (file order), then the model is retrained on all of train.in with that threshold
baked into the bias. Weights are tiny (7 features), so infer.c costs a few dozen flops per item — far cheaper
than the table family and, we expect, more accurate because the features match the injected anomaly types.
A result showing it fails: dev accuracy at or below label-linear's, which would mean the injected anomalies
are not separable by window-level temporal statistics.
```

```python
"""label-handfeat: hand-crafted temporal features + class-balanced logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features (on dequantized samples x = b*8/255 - 4, window length 64):
  0 max|d2| (spike), 1 mean|d2| (freq change), 2 max|d1|, 3 std(x), 4 mean(x[32:])-mean(x[:32]) (level shift),
  5 mean(x[48:])-mean(x[:16]) (late level shift), 6 count of sign changes of d1 (oscillation rate), 7 range.
Weights file: int32 magic 0x31464553, int32 nf, then per feature float32 mu, sd, w, then float32 bias.
Threshold tuned on the card's tuning split (last 20% of train.in rows, file order); final model trained on all rows."""
import json, struct, sys
import numpy as np

SEED, LR, EPOCHS = 1, 0.5, 400


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    f = np.empty((x.shape[0], 8), np.float64)
    f[:, 0] = np.abs(d2).max(axis=1)
    f[:, 1] = np.abs(d2).mean(axis=1)
    f[:, 2] = np.abs(d1).max(axis=1)
    f[:, 3] = x.std(axis=1)
    f[:, 4] = x[:, 32:].mean(axis=1) - x[:, :32].mean(axis=1)
    f[:, 5] = x[:, 48:].mean(axis=1) - x[:, :16].mean(axis=1)
    f[:, 6] = (d1[:, :-1] * d1[:, 1:] < 0).sum(axis=1)
    f[:, 7] = x.max(axis=1) - x.min(axis=1)
    return f


def fit(F, y):
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n, pos = len(y), y.sum()
    cw = np.where(y == 1, n / (2.0 * max(pos, 1)), n / (2.0 * max(n - pos, 1)))
    w = np.zeros(Z.shape[1])
    b = 0.0
    for _ in range(EPOCHS):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * cw / n
        gw = Z.T @ g
        gb = g.sum()
        w -= LR * gw
        b -= LR * gb
    return mu, sd, w, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    n = len(y)
    ntun = n - n * 4 // 5  # last 20% of rows, file order, is the tuning split
    mu, sd, w, _ = fit(F[:n - ntun], y[:n - ntun])
    s = ((F[n - ntun:] - mu) / sd) @ w
    cands = np.unique(s)
    th = cands[0]
    best = -1.0
    for t in cands:
        acc = ((s >= t).astype(np.float64) == y[n - ntun:]).mean()
        if acc > best:
            best, th = acc, t
    mu, sd, w, _ = fit(F, y)  # final model on all of train
    bias = -th
    out = struct.pack("<2i", 0x31464553, F.shape[1])
    for j in range(F.shape[1]):
        out += struct.pack("<3f", mu[j], sd[j], w[j])
    out += struct.pack("<f", bias)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-handfeat infer: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x31464553, int32 nf, then per feature float32 mu, sd, w, then float32 bias.
 * For each 64-byte window: dequantize, compute the 7 temporal features in double, z-score, dot with w,
 * output class 1 if score + bias >= 0 else 0, as one output record per input record. */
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
    if (nw < 8 || wb[0] != 0x53 || wb[1] != 0x45 || wb[2] != 0x46 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf != 8 || nw != 8L + (long)nf * 12 + 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *mu = (float *)(wb + 8), *sd = mu + nf, *w = sd + nf, bias;
    memcpy(&bias, wb + 8 + (long)nf * 12, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double v[64], d1[63], d2[62];
        double sum = 0, sum2 = 0;
        for (int t = 0; t < 64; t++) {
            v[t] = xi[t] * (8.0 / 255.0) - 4.0;
            sum += v[t]; sum2 += v[t] * v[t];
        }
        double maxa1 = 0, maxa2 = 0, suma2 = 0, sc = 0, mn = v[0], mx = v[0];
        for (int t = 0; t < 63; t++) d1[t] = v[t + 1] - v[t];
        for (int t = 0; t < 62; t++) d2[t] = v[t + 2] - 2.0 * v[t + 1] + v[t];
        for (int t = 0; t < 63; t++) { double a = d1[t] < 0 ? -d1[t] : d1[t]; if (a > maxa1) maxa1 = a; }
        for (int t = 0; t < 62; t++) {
            double a = d2[t] < 0 ? -d2[t] : d2[t];
            if (a > maxa2) maxa2 = a;
            suma2 += a;
            if (d1[t] * d1[t + 1] < 0) sc += 1.0;
        }
        for (int t = 1; t < 64; t++) { if (v[t] < mn) mn = v[t]; if (v[t] > mx) mx = v[t]; }
        double sh1 = 0, sh2 = 0;
        for (int t = 32; t < 64; t++) sh1 += v[t];
        for (int t = 48; t < 64; t++) sh2 += v[t];
        for (int t = 0; t < 16; t++) sh2 -= v[t];
        double mean = sum / 64.0;
        double f[8];
        f[0] = maxa2;
        f[1] = suma2 / 62.0;
        f[2] = maxa1;
        double var = sum2 / 64.0 - mean * mean;
        f[3] = var > 0 ? sqrt(var) : 0.0;
        f[4] = sh1 / 32.0 - mean;
        f[5] = sh2 / 16.0 - sum / 16.0;
        f[6] = sc;
        f[7] = mx - mn;
        double s = bias;
        for (int j = 0; j < nf; j++) s += w[j] * ((f[j] - mu[j]) / sd[j]);
        out = s >= 0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```