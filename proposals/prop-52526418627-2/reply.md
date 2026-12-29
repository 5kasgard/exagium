```hypothesis
Family: feat-spec-mlp — a handcrafted-feature MLP for anomaly windows. Instead of learning on raw bytes, extract 29 deterministic per-window features that directly match the three injected anomaly types: spike detectors (max/mean |1st and 2nd differences|), level-shift detectors (half-window means/stds, their gap, zero crossings), and frequency-change detectors (half-window stds, lag-1/lag-2 autocorrelation, linear-trend slope + residual std, and 6-band signed Fourier projections with precomputed sin/cos tables). Standardize, train a small ReLU MLP (H=12) with Adam in numpy, export all weights; infer.c recomputes the identical features from bytes and runs the forward pass. Prior record shows handcrafted spectral/statistical features (spec, featlog, anofeat, sigfeat) reach 0.98+ at a few thousand instructions — far cheaper than feat-mlp's 494k — while raw-byte conv/cnn families top out near 0.965. Expect ≥0.97 accuracy at O(10^3) instructions/item, beating label-linear on both axes. Falsification: if dev accuracy falls to the majority floor (~0.90) or below label-linear, the feature set is missing the anomaly signal.
```

```python
"""feat-spec-mlp: handcrafted statistical + spectral features -> small ReLU MLP for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Weights format: int32 magic 0x46535031, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 12
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46535031
NF = 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    """X: (n, 64) float64 decoded samples. Returns (n, F) float64, same order as infer.c."""
    n = X.shape[0]
    m = X.mean(axis=1)
    var = ((X - m[:, None]) ** 2).mean(axis=1) + 1e-12
    sd = np.sqrt(var)
    d1 = np.diff(X, axis=1)
    d2 = np.diff(X, n=2, axis=1)
    t = np.arange(NF) - (NF - 1) / 2.0
    tt = (t * t).sum()
    slope = (X - m[:, None]) @ t / tt
    resid = X - m[:, None] - slope[:, None] * t
    ang = 2.0 * math.pi * np.outer(np.arange(1, 7), np.arange(NF)) / NF
    S, Co = np.sin(ang), np.cos(ang)
    sgn = np.sign(X - m[:, None])
    cols = [
        m, sd,
        np.abs(d1).max(axis=1), np.abs(d1).mean(axis=1),
        np.abs(d2).max(axis=1), np.abs(d2).mean(axis=1),
        X[:, :32].mean(axis=1), X[:, 32:].mean(axis=1),
        np.abs(X[:, :32].mean(axis=1) - X[:, 32:].mean(axis=1)),
        X[:, :32].std(axis=1), X[:, 32:].std(axis=1),
        (sgn[:, 1:32] != sgn[:, 0:31]).sum(axis=1).astype(np.float64),
        (sgn[:, 33:64] != sgn[:, 32:63]).sum(axis=1).astype(np.float64),
        ((X[:, :-1] - m[:, None]) * (X[:, 1:] - m[:, None])).sum(axis=1) / ((NF - 1) * var),
        ((X[:, :-2] - m[:, None]) * (X[:, 2:] - m[:, None])).sum(axis=1) / ((NF - 2) * var),
        slope,
        np.sqrt((resid ** 2).mean(axis=1)),
    ]
    spec = np.concatenate([(X @ S.T) / NF, (X @ Co.T) / NF], axis=1)
    return np.column_stack(cols + [spec[:, j] for j in range(spec.shape[1])])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fv = features(X * (8.0 / 255.0) - 4.0)
    n, F = Fv.shape
    mu = Fv.mean(axis=0)
    s = Fv.std(axis=0)
    s = np.maximum(s, 1e-12)
    Z = ((Fv - mu) / s).astype(np.float64)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    step = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S_):
                S_ = S_ - S_.max(axis=1, keepdims=True)
                P = np.exp(S_)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return P / len(yy)
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(axis=0), h.T @ g + L2 * W2, g.sum(axis=0)]
            step += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mm, vv = state[i]
                mm *= 0.9; mm += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (mm / (1 - 0.9 ** step)) / (np.sqrt(vv / (1 - 0.999 ** step)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    for arr in [mu, s, W1.reshape(-1), b1, W2.reshape(-1), b2]:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-spec-mlp: ./infer weights.bin in.rec N
 * Reads 64-byte records, recomputes the 29 handcrafted features (same order as train.py),
 * standardizes, runs the ReLU MLP, writes one class byte per record. Format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 64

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

static double SIN[6][NF], COS[6][NF];
static int tables_ready = 0;
static void init_tables(void) {
    if (tables_ready) return;
    for (int kk = 1; kk <= 6; kk++)
        for (int i = 0; i < NF; i++) {
            double a = 2.0 * M_PI * kk * i / NF;
            SIN[kk - 1][i] = sin(a);
            COS[kk - 1][i] = cos(a);
        }
    tables_ready = 1;
}

static int sgn(double v) { return (v > 0) - (v < 0); }

static int F, H, C;
static const float *MU, *SD, *W1, *B1, *W2, *B2;

static void feats(const unsigned char *xi, double *f) {
    double x[NF];
    for (int j = 0; j < NF; j++) x[j] = xi[j] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int j = 0; j < NF; j++) mean += x[j];
    mean /= NF;
    double var = 0.0;
    for (int j = 0; j < NF; j++) var += (x[j] - mean) * (x[j] - mean);
    var = var / NF + 1e-12;
    double sd = sqrt(var);
    double maxa1 = 0, meana1 = 0, maxa2 = 0, meana2 = 0;
    for (int j = 0; j + 1 < NF; j++) {
        double d = fabs(x[j + 1] - x[j]);
        if (d > maxa1) maxa1 = d;
        meana1 += d;
    }
    meana1 /= NF - 1;
    for (int j = 0; j + 2 < NF; j++) {
        double d = fabs(x[j + 2] - 2.0 * x[j + 1] + x[j]);
        if (d > maxa2) maxa2 = d;
        meana2 += d;
    }
    meana2 /= NF - 2;
    double m0 = 0, m1 = 0;
    for (int j = 0; j < 32; j++) { m0 += x[j]; m1 += x[j + 32]; }
    m0 /= 32.0; m1 /= 32.0;
    double v0 = 0, v1 = 0;
    for (int j = 0; j < 32; j++) { v0 += (x[j] - m0) * (x[j] - m0); v1 += (x[j + 32] - m1) * (x[j + 32] - m1); }
    double s0 = sqrt(v0 / 32.0), s1 = sqrt(v1 / 32.0);
    long zc0 = 0, zc1 = 0;
    for (int j = 1; j < 32; j++) if (sgn(x[j] - mean) != sgn(x[j - 1] - mean)) zc0++;
    for (int j = 33; j < NF; j++) if (sgn(x[j] - mean) != sgn(x[j - 1] - mean)) zc1++;
    double lag1 = 0, lag2 = 0;
    for (int j = 0; j + 1 < NF; j++) lag1 += (x[j] - mean) * (x[j + 1] - mean);
    lag1 /= (NF - 1) * var;
    for (int j = 0; j + 2 < NF; j++) lag2 += (x[j] - mean) * (x[j + 2] - mean);
    lag2 /= (NF - 2) * var;
    double tt = 0, num = 0;
    for (int j = 0; j < NF; j++) { double t = j - (NF - 1) / 2.0; tt += t * t; num += t * (x[j] - mean); }
    double slope = num / tt, rs = 0;
    for (int j = 0; j < NF; j++) {
        double t = j - (NF - 1) / 2.0;
        double r = x[j] - mean - slope * t;
        rs += r * r;
    }
    double rstd = sqrt(rs / NF);
    int p = 0;
    f[p++] = mean; f[p++] = sd;
    f[p++] = maxa1; f[p++] = meana1;
    f[p++] = maxa2; f[p++] = meana2;
    f[p++] = m0; f[p++] = m1;
    f[p++] = fabs(m0 - m1);
    f[p++] = s0; f[p++] = s1;
    f[p++] = (double)zc0; f[p++] = (double)zc1;
    f[p++] = lag1; f[p++] = lag2;
    f[p++] = slope; f[p++] = rstd;
    for (int kk = 0; kk < 6; kk++) {
        double ssum = 0, csum = 0;
        for (int j = 0; j < NF; j++) { ssum += x[j] * SIN[kk][j]; csum += x[j] * COS[kk][j]; }
        f[p++] = ssum / NF;
    }
    for (int kk = 0; kk < 6; kk++) {
        double csum = 0;
        for (int j = 0; j < NF; j++) csum += x[j] * COS[kk][j];
        f[p++] = csum / NF;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x46535031) { fprintf(stderr, "bad weights magic\n"); return 3; }
    F = hd[1]; H = hd[2]; C = hd[3];
    if (F < 1 || H < 1 || C < 1 || C > 256 || nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *p = (const float *)(wb + 16);
    MU = p; p += F;
    SD = p; p += F;
    W1 = p; p += (long)F * H;
    B1 = p; p += H;
    W2 = p; p += (long)H * C;
    B2 = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    init_tables();
    double f[64], *z = malloc(sizeof(double) * F);
    double *a = malloc(sizeof(double) * H), *sc = malloc(sizeof(double) * C);
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != NF) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, NF); return 3; }
        feats(xi, f);
        for (int j = 0; j < F; j++) z[j] = (f[j] - (double)MU[j]) / (double)SD[j];
        for (int u = 0; u < H; u++) {
            double s = (double)B1[u];
            for (int j = 0; j < F; j++) s += z[j] * (double)W1[(long)j * H + u];
            a[u] = s > 0.0 ? s : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double s = (double)B2[c];
            for (int u = 0; u < H; u++) s += a[u] * (double)W2[(long)u * C + c];
            sc[c] = s;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```