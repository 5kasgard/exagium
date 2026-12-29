```hypothesis
Family: label-resid (hand-crafted residual/statistics features + small MLP).
Idea: the three anomaly types have direct statistical signatures — spikes show as large residuals from a
moving-average smooth, level shifts as a first-half vs second-half mean gap, frequency changes as changes in
lag-1 autocorrelation / zero-crossing rate. A 12-feature representation should separate the classes far more
sample-efficiently than 64 raw ordinal bytes fed to a linear model (label-linear), which must learn these
statistics implicitly from scratch.
Training: standardize features, one-hidden-layer ReLU net (16 units) trained with Adam, fixed seed, minutes-fast.
Failure mode: if the held-out anomalies are shaped so that none of the 12 statistics shift (e.g. spikes hidden by
noise, or frequency changes too subtle for lag-1 autocorrelation), dev accuracy will be at or below label-linear;
that result would show the feature set misses the anomaly geometry and the family should be dropped.
```
```python
"""label-resid: hand-crafted anomaly statistics + one-hidden-layer MLP for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window (computed identically in infer.c): residual r = x - moving-average(5);
max|r|, mean|r|, mean(L)-mean(R), std(L), std(R), mean r^2 L, mean r^2 R, lag-1 autocorr L and R,
zero-crossing rate L and R (about the window mean), overall mean; L/R are the two halves of the window.
Standardized features -> ReLU hidden layer H -> softmax. Adam lr 3e-3, L2 1e-4, batch 64,
epochs min(100, ceil(600000/n)).
Weights format: int32 magic 0x52455331 ("RES1"), F, H, C; then float32 mu[F], sd[F],
W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, os, struct, sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64)
    n, d = x.shape
    h = d // 2
    c = np.cumsum(np.pad(x, ((0, 0), (2, 2)), mode="edge"), axis=1)
    g = (c[:, 4:] - c[:, :-4]) / 5.0
    r = x - g
    L, R = x[:, :h], x[:, h:]
    rL, rR = r[:, :h], r[:, h:]
    F = np.zeros((n, 12))
    F[:, 0] = np.abs(r).max(axis=1)
    F[:, 1] = np.abs(r).mean(axis=1)
    F[:, 2] = L.mean(axis=1) - R.mean(axis=1)
    F[:, 3] = L.std(axis=1)
    F[:, 4] = R.std(axis=1)
    F[:, 5] = (rL ** 2).mean(axis=1)
    F[:, 6] = (rR ** 2).mean(axis=1)

    def ac(v):
        v = v - v.mean(axis=1, keepdims=True)
        return (v[:, :-1] * v[:, 1:]).sum(axis=1) / ((v * v).sum(axis=1) + 1e-12)

    F[:, 7] = ac(L)
    F[:, 8] = ac(R)
    m = x.mean(axis=1, keepdims=True)

    def zc(v):
        return ((v[:, 1:] - m) * (v[:, :-1] - m) < 0).mean(axis=1)

    F[:, 9] = zc(L)
    F[:, 10] = zc(R)
    F[:, 11] = m[:, 0]
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d >= 8 and d % 2 == 0
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    F = feats(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (12, H)) * math.sqrt(6.0 / 12)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            hact = np.maximum(a, 0)
            g = sg(hact @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(axis=0), hact.T @ g + L2 * W2, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x52455331, 12, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes the 12 statistics features of train.py per record, runs the stored MLP, writes the argmax class
 * byte per record. Weights format: int32 magic 0x52455331, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H],
 * W2[H][C], b2[C]. The weights size is validated; records must be d bytes with d even and >= 8. */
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

static double mean(const double *v, int a, int b) {
    double s = 0; for (int i = a; i < b; i++) s += v[i];
    return s / (b - a);
}

static double stdv(const double *v, int a, int b, double m) {
    double s = 0; for (int i = a; i < b; i++) { double t = v[i] - m; s += t * t; }
    return sqrt(s / (b - a));
}

static double lag1ac(const double *v, int a, int b) {
    double m = mean(v, a, b), num = 0, den = 0;
    for (int i = a; i < b; i++) { double t = v[i] - m; den += t * t; }
    for (int i = a; i + 1 < b; i++) num += (v[i] - m) * (v[i + 1] - m);
    return num / (den + 1e-12);
}

static double zcr(const double *v, int a, int b, double m) {
    int c = 0;
    for (int i = a; i + 1 < b; i++) if ((v[i] - m) * (v[i + 1] - m) < 0) c++;
    return (double)c / (b - a - 1);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52455331) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 12 || H < 1 || H > 4096 || C < 2 || C > 256 ||
        nw != 16 + 4L * (2 * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xs = malloc(4096 * sizeof(double));
    double *g = malloc(4096 * sizeof(double));
    double *r = malloc(4096 * sizeof(double));
    double *hid = malloc(sizeof(double) * H);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (int)k;
        if (d < 8 || d % 2 != 0 || d > 4096) { fprintf(stderr, "item %ld has bad length %u\n", i, k); return 3; }
        int h = d / 2;
        for (int j = 0; j < d; j++) xs[j] = xi[j];
        for (int j = 0; j < d; j++) {
            int a = j - 2 < 0 ? 0 : j - 2, b = j + 3 > d ? d : j + 3;
            g[j] = mean(xs, a, b);
        }
        for (int j = 0; j < d; j++) r[j] = xs[j] - g[j];
        double f[12];
        double mabsmax = 0, mabssum = 0;
        for (int j = 0; j < d; j++) { double a = fabs(r[j]); if (a > mabsmax) mabsmax = a; mabssum += a; }
        f[0] = mabsmax; f[1] = mabssum / d;
        f[2] = mean(xs, 0, h) - mean(xs, h, d);
        f[3] = stdv(xs, 0, h, mean(xs, 0, h));
        f[4] = stdv(xs, h, d, mean(xs, h, d));
        double s2l = 0, s2r = 0;
        for (int j = 0; j < h; j++) { s2l += r[j] * r[j]; s2r += r[h + j] * r[h + j]; }
        f[5] = s2l / h; f[6] = s2r / h;
        f[7] = lag1ac(xs, 0, h);
        f[8] = lag1ac(xs, h, d);
        double wm = mean(xs, 0, d);
        f[9] = zcr(xs, 0, h, wm);
        f[10] = zcr(xs, h, d, wm);
        f[11] = wm;
        for (int u = 0; u < H; u++) hid[u] = b1[u];
        for (int j = 0; j < 12; j++) {
            double z = ((float)f[j] - mu[j]) / sd[j];
            if (z > 30.0) z = 30.0; if (z < -30.0) z = -30.0;
            const float *w = W1 + (long)j * H;
            for (int u = 0; u < H; u++) hid[u] += z * w[u];
        }
        for (int u = 0; u < H; u++) if (hid[u] < 0) hid[u] = 0;
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            double hv = hid[u];
            const float *w = W2 + (long)u * C;
            for (int c = 0; c < C; c++) s[c] += (float)(hv * w[c]);
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```