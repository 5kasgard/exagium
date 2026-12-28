```hypothesis
Family: label-feat-mlp — a small MLP over ~19 hand-crafted signal features (max first/second difference,
halves mean shift, residual vs 5-tap moving average, lag-1/lag-8 autocorrelation per half, zero-crossing
rate per half, second-half/first-half diffusivity ratio), standardized, hidden layer 16, softmax, Adam.
Why: the three anomaly types are exactly what these features separate — spikes give huge second
differences, level shifts give half-mean asymmetry, frequency changes shift autocorrelation and
zero-crossing rates between halves. A 64-byte ordinal lookup-linear model must rediscover these
statistics indirectly from 256-d one-hot tables, which is much harder with 4000 examples.
The MLP on 19 informative features should beat label-linear on dev accuracy at far lower inference cost
(19 float features vs 64 table lookups × class logits); if dev accuracy does not beat label-linear
(and the majority floor of ~0.895 is not clearly exceeded), the hypothesis fails.
Settings (hidden size, epochs, thresholds) were chosen once on the card's tuning split (last 20% of
train.in), then retrained on all of train.
```

```python
"""Feature-MLP family for fixed-size byte label tasks (label-feat-mlp).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
19 hand-crafted signal features per window (in sd units), standardized; one ReLU hidden layer (16 units),
softmax cross-entropy, Adam lr 3e-3, L2 1e-4, minibatch 64, 200 epochs.
weights.bin: int32 magic 0x46454D31, d, nfeat, H, C; float32 mu[nfeat], sd[nfeat],
W1[nfeat][H], b1[H], W2[H][C], b2[C]. Feature order must match infer.c exactly."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x46454D31
D_MIN, SEED, H, LR, L2, BATCH, EPOCHS = 16, 1, 16, 3e-3, 1e-4, 64, 200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def corr(s, st, en, lag):
    a, b = s[:, st:en - lag], s[:, st + lag:en]
    ma, mb = a.mean(1), b.mean(1)
    da, db = a - ma[:, None], b - mb[:, None]
    va, vb = (da * da).sum(1), (db * db).sum(1)
    ca = (da * db).sum(1)
    den = np.sqrt(va * vb)
    return np.where(den > 0, ca / np.maximum(den, 1e-300), 0.0)


def zcr(s, st, en):
    a = s[:, st:en]
    n = en - st
    if n < 2:
        return np.zeros(s.shape[0])
    c = (np.signbit(a[:, 1:]) != np.signbit(a[:, :-1])).sum(1)
    return c / (n - 1)


def features(X):
    X = np.atleast_2d(X)
    n, d = X.shape
    s = (X.astype(np.float64) - 127.5) / 31.875
    h = d // 2
    d1 = np.abs(np.diff(s, axis=1))
    d2 = np.abs(s[:, 2:] - 2.0 * s[:, 1:-1] + s[:, :-2])
    m1, m2 = s[:, :h].mean(1), s[:, h:].mean(1)
    cs = np.zeros((n, d + 1))
    cs[:, 1:] = np.cumsum(s, axis=1)
    i = np.arange(2, d - 2)
    ma = (cs[:, i + 3] - cs[:, i - 1]) / 5.0
    resid = np.abs(s[:, i] - ma)
    ad1_1, ad1_2 = d1[:, :h - 1].mean(1), d1[:, h - 1:].mean(1)
    md1_1, md1_2 = d1[:, :h - 1].max(1), d1[:, h - 1:].max(1)
    a1h1, a1h2 = corr(s, 0, h, 1), corr(s, h, d, 1)
    a8h1, a8h2 = corr(s, 0, h, 8), corr(s, h, d, 8)
    z1, z2 = zcr(s, 0, h), zcr(s, h, d)
    F = np.column_stack([
        d1.max(1), d2.max(1), m2 - m1, np.abs(m2 - m1), s.std(1), resid.max(1),
        (d1 > 3.0).mean(1), d1.mean(1),
        a1h1, a1h2, np.abs(a1h2 - a1h1),
        a8h1, a8h2, np.abs(a8h2 - a8h1),
        z1, z2, np.abs(z2 - z1),
        ad1_2 / (ad1_1 + 1e-6), md1_2 - md1_1,
    ])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    F = features(X)
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    W1 = (rng.normal(0, math.sqrt(2.0 / nf), (nf, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            hact = np.maximum(a, 0)
            S = hact @ W2 + b2
            S = S - S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hact.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for j, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[j]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", MAGIC, d, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-MLP family (label-feat-mlp): ./infer weights.bin in.rec N
 * Each input record is d bytes (d from the weights header); output is one byte, the argmax class
 * (first max wins). Feature computation must match train.py exactly (same order, same units).
 * weights.bin: int32 magic 0x46454D31, d, nfeat, H, C; float32 mu[nf], sd[nf],
 * W1[nf*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 512

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

static double corr(const double *s, int st, int en, int lag) {
    int n = en - st - lag;
    if (n < 3) return 0.0;
    double ma = 0, mb = 0;
    for (int i = 0; i < n; i++) { ma += s[st + i]; mb += s[st + i + lag]; }
    ma /= n; mb /= n;
    double va = 0, vb = 0, ca = 0;
    for (int i = 0; i < n; i++) {
        double da = s[st + i] - ma, db = s[st + i + lag] - mb;
        va += da * da; vb += db * db; ca += da * db;
    }
    double den = sqrt(va * vb);
    return den > 0.0 ? ca / den : 0.0;
}

static double zcr(const double *s, int st, int en) {
    int n = en - st;
    if (n < 2) return 0.0;
    int c = 0;
    for (int i = 1; i < n; i++)
        if ((s[st + i - 1] < 0) != (s[st + i] < 0)) c++;
    return (double)c / (n - 1);
}

static void features(const unsigned char *b, int d, double *f) {
    double s[MAXD];
    int h = d / 2;
    for (int i = 0; i < d; i++) s[i] = ((double)b[i] - 127.5) / 31.875;
    double maxd1 = 0, maxd2 = 0, sumd1 = 0, cnt = 0;
    double ad1_1 = 0, ad1_2 = 0, md1_1 = 0, md1_2 = 0;
    int n1 = h - 1, n2 = d - 1 - h;
    for (int i = 0; i < d - 1; i++) {
        double a = fabs(s[i + 1] - s[i]);
        if (a > maxd1) maxd1 = a;
        sumd1 += a;
        if (a > 3.0) cnt += 1.0;
        if (i < n1) { ad1_1 += a; if (a > md1_1) md1_1 = a; }
        else { ad1_2 += a; if (a > md1_2) md1_2 = a; }
    }
    for (int i = 0; i < d - 2; i++) {
        double a = fabs(s[i + 2] - 2.0 * s[i + 1] + s[i]);
        if (a > maxd2) maxd2 = a;
    }
    double m1 = 0, m2 = 0;
    for (int i = 0; i < h; i++) { m1 += s[i]; m2 += s[h + i]; }
    m1 /= h; m2 /= h;
    double mean = 0;
    for (int i = 0; i < d; i++) mean += s[i];
    mean /= d;
    double va = 0;
    for (int i = 0; i < d; i++) va += (s[i] - mean) * (s[i] - mean);
    double sd = sqrt(va / d);
    double maxres = 0;
    if (d >= 5) {
        for (int i = 2; i <= d - 3; i++) {
            double ma = (s[i - 2] + s[i - 1] + s[i] + s[i + 1] + s[i + 2]) / 5.0;
            double a = fabs(s[i] - ma);
            if (a > maxres) maxres = a;
        }
    }
    double a1h1 = corr(s, 0, h, 1), a1h2 = corr(s, h, d, 1);
    double a8h1 = corr(s, 0, h, 8), a8h2 = corr(s, h, d, 8);
    double z1 = zcr(s, 0, h), z2 = zcr(s, h, d);
    int k = 0;
    f[k++] = maxd1;
    f[k++] = maxd2;
    f[k++] = m2 - m1;
    f[k++] = fabs(m2 - m1);
    f[k++] = sd;
    f[k++] = maxres;
    f[k++] = cnt / (d - 1);
    f[k++] = sumd1 / (d - 1);
    f[k++] = a1h1;
    f[k++] = a1h2;
    f[k++] = fabs(a1h2 - a1h1);
    f[k++] = a8h1;
    f[k++] = a8h2;
    f[k++] = fabs(a8h2 - a8h1);
    f[k++] = z1;
    f[k++] = z2;
    f[k++] = fabs(z2 - z1);
    f[k++] = ad1_2 / n2 / (ad1_1 / n1 + 1e-6);
    f[k++] = md1_2 - md1_1;
}

static void put_rec(FILE *fp, const unsigned char *r, uint32_t k) {
    unsigned char hdr[4] = {(unsigned char)(k & 255), (unsigned char)(k >> 8 & 255),
                            (unsigned char)(k >> 16 & 255), (unsigned char)(k >> 24)};
    fwrite(hdr, 1, 4, fp);
    fwrite(r, 1, k, fp);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    if (N < 0) { fprintf(stderr, "bad N\n"); return 2; }
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || wb[0]) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, nf, H, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4);
    memcpy(&H, wb + 12, 4); memcpy(&C, wb + 16, 4);
    if (magic != 0x46454D31 || d < 16 || d > MAXD || nf < 1 || nf > 256 || H < 1 || H > 256 || C < 1 || C > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expect = 20 + 4L * (2L * nf + (long)nf * H + H + (long)H * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 20);
    const float *sd = mu + nf;
    const float *W1 = sd + nf;
    const float *b1 = W1 + (long)nf * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * nf);
    double *hid = malloc(sizeof(double) * H);
    double *sc = malloc(sizeof(double) * C);
    if (!f || !hid || !sc) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < nf; j++)
                a += (f[j] - (double)mu[j]) / (double)sd[j] * (double)W1[(long)j * H + u];
            hid[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double a = b2[c];
            for (int u = 0; u < H; u++) a += hid[u] * (double)W2[(long)u * C + c];
            sc[c] = a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```