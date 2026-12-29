```hypothesis
Family: label-handmlp — 16 handcrafted time-domain statistics per 64-sample window (mean, sd, extremes, max deviation from mean, first/second-difference stats, drift, lag-1/2 autocorrelation, split-half contrasts of mean/sd/diff-energy, peak amplitude) fed to a small ReLU MLP.
Why: the three anomaly types (spike, level shift, frequency change) are each captured directly by a few of these features, so a 16-input MLP generalizes far better than a 64*256-entry byte-table linear model and runs in ~a few hundred instructions per item.
Prior evidence: feat/sigfeat families with hand statistics reached 0.9795–0.9815 at low cost; a nonlinear head should close the gap toward 0.985+ while staying cheap.
Failure signal: if dev accuracy <= ~0.97 (label-linear's neighbourhood) or the split-half contrasts misfire, the features do not separate the anomaly types and the family should be dropped.
```

```python
"""Hand-crafted anomaly features + small MLP (label-handmlp).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
16 time-domain statistics per 64-byte window, z-scored, then a D->H->C ReLU net trained with Adam.
Weights: 6x int32 header (magic, D, H, C, ilen, 0), then float64 mu[D], sd[D], W1[D][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 12, 3e-3, 1e-4, 64, 600000, 200
MAGIC = 0x31464541  # "AEF1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = v.shape[1]
    h = n // 2
    m = v.mean(1, keepdims=True)
    vc = v - m
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    ad1 = np.abs(d1)
    sd = v.std(1)
    den1 = (vc[:, :-1] ** 2).sum(1) + 1e-12
    den2 = (vc[:, :-2] ** 2).sum(1) + 1e-12
    F = np.stack([
        m[:, 0],
        sd,
        v.min(1),
        v.max(1),
        np.abs(vc).max(1),
        ad1.max(1),
        ad1.mean(1),
        v[:, -1] - v[:, 0],
        (vc[:, :-1] * vc[:, 1:]).sum(1) / den1,
        (vc[:, :-2] * vc[:, 2:]).sum(1) / den2,
        ad1[:, (n - 1) // 2 + 1:].mean(1) - ad1[:, :(n - 1) // 2 + 1].mean(1),
        np.abs(d2).mean(1),
        np.abs(d2).max(1),
        v[:, h:].mean(1) - v[:, :h].mean(1),
        v[:, h:].std(1) - v[:, :h].std(1),
        np.abs(v).max(1),
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C, D = card["classes"], 16
    F = feats(Xb)
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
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
            a = z @ W1 + b1
            hh = np.maximum(a, 0)
            S = hh @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hh.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mm, vv = state[i]
                mm *= 0.9; mm += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<6i", MAGIC, D, H, C, Xb.shape[1], 0)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-handmlp: ./infer weights.bin in.rec N
 * Recomputes the same 16 time-domain features as train.py (double precision), z-scores them,
 * runs D->H->C ReLU net, writes one class byte per record. Header: 6 int32 (magic, D, H, C, ilen, 0),
 * then float64 mu[D], sd[D], float32 W1[D][H], b1[H], W2[H][C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXLEN 1024

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void feats(const unsigned char *b, int n, double *f) {
    double v[MAXLEN];
    for (int i = 0; i < n; i++) v[i] = b[i] * (8.0 / 255.0) - 4.0;
    int h = n / 2, half = (n - 1) / 2 + 1; /* split of the 63 diffs */
    double m = 0.0;
    for (int i = 0; i < n; i++) m += v[i];
    m /= n;
    double var = 0.0, mn = v[0], mx = v[0], mad = 0.0, mabs = 0.0;
    for (int i = 0; i < n; i++) {
        double d = v[i] - m;
        var += d * d;
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
        if (fabs(d) > mad) mad = fabs(d);
        if (fabs(v[i]) > mabs) mabs = fabs(v[i]);
    }
    double sd = sqrt(var / n);
    double s1 = 0.0, s2 = 0.0, d1max = 0.0, d1sum = 0.0, d1h1 = 0.0, d1h2 = 0.0;
    double d2sum = 0.0, d2max = 0.0, num1 = 0.0, num2 = 0.0;
    for (int i = 0; i + 1 < n; i++) {
        double d = v[i + 1] - v[i];
        double ad = fabs(d);
        s1 += d; s2 += ad; d1sum += ad;
        if (ad > d1max) d1max = ad;
        if (i < half) d1h1 += ad; else d1h2 += ad;
        num1 += (v[i] - m) * (v[i + 1] - m);
    }
    for (int i = 0; i + 2 < n; i++) {
        double d = fabs(v[i + 2] - 2.0 * v[i + 1] + v[i]);
        d2sum += d;
        if (d > d2max) d2max = d;
        num2 += (v[i] - m) * (v[i + 2] - m);
    }
    int nd1 = n - 1, nd2 = n - 2;
    double den1 = 0.0, den2 = 0.0, sh1 = 0.0, sh2 = 0.0, sv1 = 0.0, sv2 = 0.0;
    for (int i = 0; i < n; i++) {
        double d = v[i] - m;
        if (i + 1 < n) den1 += d * d;
        if (i + 2 < n) den2 += d * d;
        if (i < h) { sh1 += v[i]; } else { sh2 += v[i]; }
    }
    for (int i = h; i < n; i++) sv2 += (v[i] - sh2 / (n - h)) * (v[i] - sh2 / (n - h));
    for (int i = 0; i < h; i++) sv1 += (v[i] - sh1 / h) * (v[i] - sh1 / h);
    f[0] = m;
    f[1] = sd;
    f[2] = mn;
    f[3] = mx;
    f[4] = mad;
    f[5] = d1max;
    f[6] = d1sum / nd1;
    f[7] = v[n - 1] - v[0];
    f[8] = num1 / (den1 + 1e-12);
    f[9] = num2 / (den2 + 1e-12);
    f[10] = d1h2 / (nd1 - half) - d1h1 / half;
    f[11] = d2sum / nd2;
    f[12] = d2max;
    f[13] = sh2 / (n - h) - sh1 / h;
    f[14] = sqrt(sv2 / (n - h)) - sqrt(sv1 / h);
    f[15] = mabs;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24 || memcmp(wb, "\x41\x45\x46\x31", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t D, Hh, C, ilen;
    memcpy(&D, wb + 4, 4); memcpy(&Hh, wb + 8, 4); memcpy(&C, wb + 12, 4); memcpy(&ilen, wb + 16, 4);
    if (D != 16 || C < 1 || C > 256 || Hh < 1 || ilen < 1 || ilen > MAXLEN) { fprintf(stderr, "bad weights\n"); return 3; }
    long need = 24L + 8L * (2L * D) + 4L * ((long)D * Hh + Hh + (long)Hh * C + C);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 24);
    const double *sd = mu + D;
    const float *W1 = (const float *)(sd + D);
    const float *b1 = W1 + (long)D * Hh;
    const float *W2 = b1 + Hh;
    const float *b2 = W2 + (long)Hh * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[16], z[16];
    float hid[256], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != ilen) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, ilen); return 3; }
        feats(xi, ilen, f);
        for (int j = 0; j < D; j++) z[j] = (f[j] - mu[j]) / sd[j];
        for (int u = 0; u < Hh; u++) {
            double a = b1[u];
            for (int j = 0; j < D; j++) a += z[j] * (double)W1[(long)j * Hh + u];
            hid[u] = a > 0.0 ? (float)a : 0.0f;
        }
        int best = 0;
        for (int c = 0; c < C; c++) {
            double sc = b2[c];
            for (int u = 0; u < Hh; u++) sc += hid[u] * (double)W2[(long)u * C + c];
            s[c] = (float)sc;
            if (c > 0 && s[c] > s[best]) best = c;
        }
        unsigned char ob = (unsigned char)best;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&ob, 1, 1, stdout);
    }
    return 0;
}
```