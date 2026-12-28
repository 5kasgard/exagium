```hypothesis
Family: featres-median — robust residual features + small MLP, a new family (not in the repo list).
Idea: anomaly types here are local, so first remove the smooth sinusoid baseline with a median-of-5
filter per window (robust to a single +/−8sd spike), then summarize the window as 64 residuals plus
8 cheap scalar contrasts: half-mean difference (level shift), mean|diff| and zero-crossing rate and
std per half (frequency change), max|r|, fraction |r|>3. Train a deterministic 72→16→2 ReLU MLP with
Adam in numpy; export standardized features + weights; infer.c recomputes the features in double and
runs the forward pass (~few k instructions/item, no per-byte table of 256×64 floats to walk).
Why it should win: the existing frontier shows feature-based models dominate (0.9805–0.9860), and
median residuals are near-ideal sufficient statistics for spike and shift anomalies, unlike raw-byte
tables (label-linear) or CNNs (≤0.965).
Failure signal: if dev accuracy stays ≤ label-linear (≈0.96–0.97 class) or the robust filter blurs
the frequency-change cue (both halves match), the family does not help and should be dropped.
```

```python
"""featres-median: robust median-filter residual features + small ReLU MLP for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single process)
Features (all computed identically in infer.c, in double):
  r[0..63]  = (x[i] - median5(x, i)) / window_sd
  lvl       = (mean(last 32) - mean(first 32)) / sd
  mad1,mad2 = mean|x[i+1]-x[i]| over first/second half of diffs / sd
  zc1,zc2   = zero-crossing rate of the diff within each half
  sd1,sd2   = population std of first/second half / sd
  maxr, fr3 = max|r|, fraction of |r|>3
Weights: int32 magic 0x46454D33, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C].
Feature f is standardized with the stored mu/sd before the net."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454D33


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    s = X.astype(np.float64)
    win = 64
    cli = np.clip(np.arange(win)[:, None] + np.arange(-2, 3)[None, :], 0, win - 1)
    med = np.median(s[:, cli], axis=2)
    mu = s.mean(axis=1, keepdims=True)
    sd = s.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-9, 1.0, sd)
    r = (s - med) / sd
    d = np.diff(s, axis=1)
    half = win // 2
    lvl = (s[:, half:].mean(axis=1, keepdims=True) - s[:, :half].mean(axis=1, keepdims=True)) / sd
    d1, d2 = d[:, :half - 1], d[:, half:]
    mad1 = np.abs(d1).mean(axis=1, keepdims=True) / sd
    mad2 = np.abs(d2).mean(axis=1, keepdims=True) / sd
    zc1 = (np.abs(np.diff(np.sign(d1), axis=1)) / 2.0).mean(axis=1, keepdims=True)
    zc2 = (np.abs(np.diff(np.sign(d2), axis=1)) / 2.0).mean(axis=1, keepdims=True)
    sd1 = s[:, :half].std(axis=1, keepdims=True) / sd
    sd2 = s[:, half:].std(axis=1, keepdims=True) / sd
    maxr = np.abs(r).max(axis=1, keepdims=True)
    fr3 = (np.abs(r) > 3.0).mean(axis=1, keepdims=True)
    return np.concatenate([r, lvl, mad1, mad2, zc1, zc2, sd1, sd2, maxr, fr3], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n, D = F.shape
    fm, fs = F.mean(axis=0), F.std(axis=0)
    fs = np.where(fs < 1e-9, 1.0, fs)
    Z = ((F - fm) / fs).astype(np.float64)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0.0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float64)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(axis=0), h.T @ g + L2 * W2, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, D, H, C)
    out += fm.astype("<f4").tobytes() + fs.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featres-median infer: ./infer weights.bin in.rec N
 * Recomputes the median-residual features in double, standardizes with stored mu/sd, runs the MLP,
 * writes one output byte (argmax class) per input record. Weights format: see train.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WIN 64
#define HALF 32
#define NEXTRA 8
#define NF (WIN + NEXTRA)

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

static double dsgn(double v) { return (v > 0) - (v < 0); }

static double popstd(const double *x, int n, double mu) {
    double s = 0.0;
    for (int i = 0; i < n; i++) { double e = x[i] - mu; s += e * e; }
    return sqrt(s / n);
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* median of 5 clamped-neighbourhood samples, matching np.median (odd count: middle element) */
static double med5(const double *s, int i) {
    double v[5];
    for (int k = 0; k < 5; k++) {
        int j = i + k - 2;
        if (j < 0) j = 0;
        if (j >= WIN) j = WIN - 1;
        v[k] = s[j];
    }
    qsort(v, 5, sizeof(double), cmpd);
    return v[2];
}

static void features(const unsigned char *xb, double *z) {
    double s[WIN], d[WIN - 1], f[NF];
    for (int i = 0; i < WIN; i++) s[i] = (double)xb[i];
    double mu = 0.0;
    for (int i = 0; i < WIN; i++) mu += s[i];
    mu /= WIN;
    double sd = popstd(s, WIN, mu);
    if (sd < 1e-9) sd = 1.0;
    for (int i = 0; i < WIN; i++) f[i] = (s[i] - med5(s, i)) / sd;
    for (int i = 0; i < WIN - 1; i++) d[i] = s[i + 1] - s[i];
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < HALF; i++) { m1 += s[i]; m2 += s[HALF + i]; }
    m1 /= HALF; m2 /= HALF;
    f[WIN + 0] = (m2 - m1) / sd;
    double mad1 = 0.0, mad2 = 0.0;
    for (int i = 0; i < HALF - 1; i++) { mad1 += fabs(d[i]); mad2 += fabs(d[HALF + i]); }
    f[WIN + 1] = (mad1 / (HALF - 1)) / sd;
    f[WIN + 2] = (mad2 / (HALF - 1)) / sd;
    double zc1 = 0.0, zc2 = 0.0;
    for (int i = 0; i < HALF - 2; i++) {
        zc1 += fabs(dsgn(d[i + 1]) - dsgn(d[i]));
        zc2 += fabs(dsgn(d[HALF + i + 1]) - dsgn(d[HALF + i]));
    }
    f[WIN + 3] = (zc1 / 2.0) / (HALF - 2);
    f[WIN + 4] = (zc2 / 2.0) / (HALF - 2);
    f[WIN + 5] = popstd(s, HALF, m1) / sd;
    f[WIN + 6] = popstd(s + HALF, HALF, m2) / sd;
    double mx = 0.0; int c3 = 0;
    for (int i = 0; i < WIN; i++) {
        double ar = fabs(f[i]);
        if (ar > mx) mx = ar;
        if (ar > 3.0) c3++;
    }
    f[WIN + 7] = (double)c3 / WIN;
    (void)z; /* z filled by caller via out pointer below */
    for (int i = 0; i < NF; i++) z[i] = f[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, D, H, C;
    memcpy(&magic, wb, 4); memcpy(&D, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x46454D33 || D != NF || H < 1 || C != 2) { fprintf(stderr, "bad weights\n"); return 3; }
    long want = 16 + 4L * (2L * D + (long)D * H + H + (long)H * C + C);
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *fsd = mu + D;
    const float *W1 = fsd + D, *b1 = W1 + (long)D * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double z[NF], hbuf[ /* H */ 4096];
    if (H > 4096) { fprintf(stderr, "bad weights\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != WIN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, WIN); return 3; }
        features(xi, z);
        for (int f = 0; f < D; f++) z[f] = (z[f] - (double)mu[f]) / ((double)fsd[f] < 1e-9 ? 1.0 : (double)fsd[f]);
        double sc[2];
        for (int c = 0; c < C; c++) sc[c] = (double)b2[c];
        for (int u = 0; u < H; u++) {
            double a = (double)b1[u];
            const float *wr = W1 + (long)u; /* W1 stored F-major? no: W1[D*H] row-major over D, column u */
            for (int f = 0; f < D; f++) a += z[f] * (double)W1[(long)f * H + u];
            double hv = a > 0.0 ? a : 0.0;
            hbuf[u] = hv;
            for (int c = 0; c < C; c++) sc[c] += hv * (double)W2[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char rec[1] = {best};
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(rec, 1, 1, stdout);
    }
    free(wb); free(x);
    return 0;
}
```