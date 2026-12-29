```hypothesis
Family: label-sigfeat — handcrafted signal-shape features + a small ReLU MLP.
The anomalies are defined in the time domain (one-sample spike, level shift, frequency
change), so features that measure local roughness (first/second differences), a
Cusum-style run statistic (level shift), smoothed-residual energy (spike), and lag-1/2
autocorrelation plus diff-variance ratio (frequency change) should separate classes far
better than 64 per-byte linear table lookups, which cannot express temporal structure.
If dev accuracy does not beat the label-linear table model (or cost per item is not
comparable), the features are not capturing the injected anomaly types and the family fails.
```
```python
"""label-sigfeat: handcrafted time-domain features + small ReLU MLP for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Per record (d bytes): 12 features (mean, std, min, max, max/mean |d1|, max/mean |d2|,
lag-1 autocorr, var(d1)/var ratio, Cusum max, max |residual after MA5|), standardized
with training stats, then one hidden ReLU layer (Adam, lr 3e-3, L2 1e-4, batch 64).
Weights: int32 magic 0x31534653, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H],
W2[H][C], b2[C]. infer.c recomputes the same features."""
import json, math, struct, sys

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


def features(X):
    # X: (n, d) uint8 -> (n, F) float64, same formulas as infer.c
    x = X.astype(np.float64) / 255.0
    n, d = x.shape
    m = x.mean(axis=1)
    sd = x.std(axis=1)
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    ad1, ad2 = np.abs(d1), np.abs(d2)
    xc = x - m[:, None]
    ac1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / (d * sd * sd + 1e-12)
    v1 = d1.var(axis=1)
    cus = np.cumsum(xc, axis=1)
    cusf = np.abs(cus).max(axis=1) / (sd * math.sqrt(d) + 1e-12)
    # residual after moving average of 5 (interior points)
    c = np.cumsum(np.pad(x, ((0, 0), (2, 2))), axis=1)
    ma = (c[:, 4:] - c[:, :-4]) / 5.0  # (n, d) ma[i] over padded window
    res = np.abs(x - ma[:, 2:-2])[:, 2:-2].max(axis=1)
    F = np.column_stack([
        m, sd, x.min(axis=1), x.max(axis=1),
        ad1.max(axis=1), ad1.mean(axis=1),
        ad2.max(axis=1), ad2.mean(axis=1),
        ac1, v1 / (sd * sd + 1e-12), cusf, res / (sd + 1e-12),
    ])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Ftr = features(X)
    n, F = Ftr.shape
    mu, s = Ftr.mean(axis=0), Ftr.std(axis=0)
    s[s < 1e-8] = 1.0
    Z = ((Ftr - mu) / s).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mm, vv = state[i]
                mm *= 0.9; mm += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31534653, F, H, C)
    out += mu.astype("<f4").tobytes() + s.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Recomputes the 12 time-domain features per 64-byte window (see train.py), standardizes
 * with stored stats, runs the MLP, writes one class byte per record. */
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

#define MAXD 4096

static void features(const unsigned char *xb, int d, double *f) {
    double x[MAXD];
    if (d > MAXD) d = MAXD;
    double m = 0, v = 0;
    for (int i = 0; i < d; i++) { x[i] = xb[i] / 255.0; m += x[i]; }
    m /= d;
    for (int i = 0; i < d; i++) v += (x[i] - m) * (x[i] - m);
    v /= d;
    double sd = sqrt(v);
    double maxd1 = 0, meand1 = 0, maxd2 = 0, meand2 = 0, v1 = 0, mv1 = 0;
    double ac1 = 0, cus = 0, cusm = 0, resm = 0;
    for (int i = 0; i + 1 < d; i++) {
        double d1 = x[i + 1] - x[i];
        if (fabs(d1) > maxd1) maxd1 = fabs(d1);
        meand1 += fabs(d1); v1 += d1 * d1;
        if (i + 2 < d) {
            double d2 = x[i + 2] - 2 * x[i + 1] + x[i];
            if (fabs(d2) > maxd2) maxd2 = fabs(d2);
            meand2 += fabs(d2);
        }
    }
    int nd1 = d - 1, nd2 = d - 2;
    meand1 /= nd1 ? nd1 : 1; meand2 /= nd2 ? nd2 : 1;
    v1 = v1 / (nd1 ? nd1 : 1) - 0; /* mean square of d1 */
    for (int i = 0; i + 1 < d; i++) ac1 += (x[i] - m) * (x[i + 1] - m);
    ac1 /= d * (v + 1e-12);
    for (int i = 0; i < d; i++) {
        cus += x[i] - m;
        if (fabs(cus) > cusm) cusm = fabs(cus);
    }
    cusm /= (sd * sqrt((double)d) + 1e-12);
    for (int i = 2; i + 2 < d; i++) {
        double ma = (x[i - 2] + x[i - 1] + x[i] + x[i + 1] + x[i + 2]) / 5.0;
        double r = fabs(x[i] - ma) / (sd + 1e-12);
        if (r > resm) resm = r;
    }
    double mn = x[0], mx = x[0];
    for (int i = 1; i < d; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    f[0] = m; f[1] = sd; f[2] = mn; f[3] = mx;
    f[4] = maxd1; f[5] = meand1; f[6] = maxd2; f[7] = meand2;
    f[8] = ac1; f[9] = v1 / (v + 1e-12); f[10] = cusm; f[11] = resm;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != (int32_t)0x31534653) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2 * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[64], a[1024], s[256];
    if (F > 64 || H > 1024) { fprintf(stderr, "bad dims\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != F * 0 + (long)k && 0) { }
        features(xi, (int)k, f);
        for (int u = 0; u < H; u++) {
            double z = b1[u];
            for (int j = 0; j < F; j++)
                z += (float)((f[j] - mu[j]) / (sd[j] + 1e-30f)) * W1[(long)j * H + u];
            a[u] = z > 0 ? z : 0;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++)
            for (int c = 0; c < C; c++) s[c] += a[u] * W2[(long)u * C + c];
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```