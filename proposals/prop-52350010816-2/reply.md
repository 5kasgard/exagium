```hypothesis
Family: anomaly-stats-mlp — hand-crafted residual/statistics features + one small ReLU hidden layer.
The three anomaly types (single spike, level shift, frequency change) are exactly the kinds of local
dynamics that first differences and window summary statistics expose: spikes blow up max|dev|/skew of
diffs, level shifts blow up mean absolute deviation and diff-sign runs, frequency change shows up in
diff variance. Prior evidence agrees: anofeat/sigfeat/featmlp reached 0.975–0.9815 at low cost, so a
feature family that inlines diff + robust stats (mean, std, min, max, median, mean|dev|, max|abs|,
skew) over the raw and differenced z-scored window, standardized, then a 16-unit hidden MLP trained
with weighted Adam, should land near 0.98 accuracy at ~2–4k instructions/item — beating label-linear
(plain per-byte tables, no temporal features) and matching the cheap end of the front. Features are
computed identically in train.py and infer.c (same formulas, double precision in C). If dev accuracy
stays at or below the label-linear floor (~0.92 majority level) it shows these statistics do not
capture the injected anomaly modes and the family fails.
```

```python
"""Anomaly-stats-mlp: diff + robust window statistics features -> 16-unit ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (per 64-byte window): 64 raw z-scores (per-column train mean/sd), 63 z-scored first
differences, and 8 statistics (mean, std, min, max, median, mean|dev|, max|abs|, skew) of the raw
and differenced series. All features standardized by training mean/sd. Weighted cross-entropy
(positives x3), Adam lr 2e-3, L2 1e-4, minibatch 64, 150 epochs.
Weights file: int32 magic 0x41465331, d, H, C; float32 mu[d], sd[d], inv_dsd,
fmu[F], fsd[F], W1[F][H] (f-major), b1[H], W2[H][C], b2[C];  F = 2d - 1 + 16."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, POSW = 1, 2e-3, 1e-4, 64, 600000, 150, 3.0
NST = 8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def stats(A):
    m = A.mean(1)
    dv = A - m[:, None]
    s = np.sqrt((dv * dv).mean(1))
    return np.stack([
        m, s, A.min(1), A.max(1), np.median(A, 1),
        np.abs(dv).mean(1), np.abs(A).max(1),
        (dv ** 3).mean(1) / (s ** 3 + 1e-9),
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    mu = X.mean(0)
    sd = X.std(0)
    sd[sd < 1e-9] = 1.0
    raw = (X - mu) / sd
    dd = np.diff(raw, axis=1)
    dsd = dd.std()
    if dsd < 1e-9:
        dsd = 1.0
    df = dd / dsd
    F = np.concatenate([raw, df, stats(raw), stats(df)], axis=1)
    fm = F.mean(0)
    fs = F.std(0)
    fs[fs < 1e-9] = 1.0
    Z = ((F - fm) / fs).astype(np.float64)
    n, k = Z.shape

    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st_ in range(0, n, BATCH):
            idx = order[st_:st_ + BATCH]
            z, yy = Z[idx], y[idx]
            w = np.where(yy == 1, POSW, 1.0)
            ws = w.sum()
            S = z @ W1 + b1
            h = np.maximum(S, 0)
            Sc = h @ W2 + b2
            Sc = Sc - Sc.max(1, keepdims=True)
            P = np.exp(Sc)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= (w / ws)[:, None]
            g = P
            gh = (g @ W2.T) * (S > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x41465331, d, H, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += struct.pack("<f", 1.0 / dsd)
    out += fm.astype("<f4").tobytes()
    out += fs.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Anomaly-stats-mlp: ./infer weights.bin in.rec N
 * Features rebuilt exactly as in train.py (see format there), then a small ReLU MLP.
 * Output: one byte per record, the argmax class (first max wins). */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double median(const double *v, int n) {
    double b[64];
    int m = n < 64 ? n : 64;
    for (int i = 0; i < m; i++) b[i] = v[i];
    for (int i = 1; i < m; i++) {          /* insertion sort, deterministic */
        double x = b[i]; int j = i - 1;
        while (j >= 0 && b[j] > x) { b[j + 1] = b[j]; j--; }
        b[j + 1] = x;
    }
    return (m & 1) ? b[m / 2] : 0.5 * (b[m / 2 - 1] + b[m / 2]);
}

/* out[0..7]: mean, std, min, max, median, mean|dev|, max|abs|, skew — matches train.py */
static void wstats(const double *v, int n, double *out) {
    double m = 0, s2 = 0, a3 = 0, ma = 0, mxa = 0, mn = v[0], mx = v[0];
    for (int i = 0; i < n; i++) m += v[i];
    m /= n;
    for (int i = 0; i < n; i++) {
        double dv = v[i] - m;
        s2 += dv * dv; a3 += dv * dv * dv; ma += fabs(dv);
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
        if (fabs(v[i]) > mxa) mxa = fabs(v[i]);
    }
    s2 /= n; double s = sqrt(s2); a3 /= n; ma /= n;
    out[0] = m; out[1] = s; out[2] = mn; out[3] = mx;
    out[4] = median(v, n); out[5] = ma; out[6] = mxa;
    out[7] = a3 / (s * s * s + 1e-9);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x41465331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d < 2 || d > 64 || H < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long F = 2L * d - 1 + 16;
    long expected = 16 + 4L * (2L * d + 1 + 2 * F + (long)F * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + d;
    const float *inv_dsd = sd + d;
    const float *fmu = inv_dsd + 1;
    const float *fsd = fmu + F;
    const float *W1 = fsd + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *feat = malloc(sizeof(double) * F);
    double *raw = malloc(sizeof(double) * d);
    double *dfv = malloc(sizeof(double) * (d - 1));
    double *h = malloc(sizeof(double) * H);
    double *sc = malloc(sizeof(double) * C);
    unsigned char best = 0;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            raw[j] = ((double)xi[j] - mu[j]) / sd[j];
            feat[j] = raw[j];
        }
        for (int j = 0; j < d - 1; j++) {
            dfv[j] = (raw[j + 1] - raw[j]) * (double)*inv_dsd;
            feat[d + j] = dfv[j];
        }
        wstats(raw, d, feat + 2 * d - 1);
        wstats(dfv, d - 1, feat + 2 * d - 1 + 8);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (long f = 0; f < F; f++)
                a += ((feat[f] - (double)fmu[f]) / (fsd[f] > 0 ? (double)fsd[f] : 1e-9)) * (double)W1[f * H + u];
            h[u] = a > 0 ? a : 0;
        }
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int u = 0; u < H; u++) s += h[u] * (double)W2[(long)u * C + c];
            sc[c] = s;
        }
        int bc = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[bc]) bc = c;
        best = (unsigned char)bc;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```