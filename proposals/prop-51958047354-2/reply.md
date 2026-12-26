```hypothesis
Family "anofeat-mlp": hand-crafted anomaly features + tiny standardized MLP.
The anomalies are defined by structure (spike, level shift, frequency change), so features that
measure exactly those statistics (rolling-mean deviation, half-window mean shift, per-frequency
Goertzel powers / spectral shape, diff extremes, autocorrelation) should separate classes far
better than raw-byte lookup tables, which label-linear must learn from scratch. The trig tables
are stored in the weights file so inference is a few thousand MACs, far below feat-mlp's 494k.
A decision threshold tuned on the card's tuning split recovers the operating point under 10%
class imbalance. Failure mode: if features don't separate the three anomaly types, accuracy will
stall near label-linear's 0.9595 while costing more; then this family loses on both axes.
```

```python
"""anofeat-mlp: hand-crafted anomaly features + small ReLU MLP for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1)
Features (24): mean, sd, min, max, range, mean|d1|, max|d1|, max|d2|, half-window mean shift,
max |x - trailing 8-mean|, count |x-mean|>3sd, zero crossings of d1, lag-1 autocorrelation,
log Goertzel powers at k=1..8 cycles/window, argmax k, second/best power ratio, spectral entropy.
Goertzel trig tables are stored in the weights so infer.c just does multiply-accumulates.
Weights: int32 magic 0x41463131, F, H, C; float32 mu[F], sd[F], cosT[8*64], sinT[8*64],
W1[F*H], b1[H], W2[H*C], b2[C], thr. Decision: class 1 iff (logit1 - logit0) > thr,
threshold tuned on the tuning split (last 20% of train.in, file order), then retrained on all.
"""
import json, math, struct, sys

import numpy as np

D, K, H = 64, 8, 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 400
MAGIC = 0x41463131
F = 24

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

IDX = np.arange(D, dtype=np.float64)
COS = np.cos(2.0 * np.pi * np.outer(np.arange(1, K + 1), IDX) / D)  # (8,64)
SIN = np.sin(2.0 * np.pi * np.outer(np.arange(1, K + 1), IDX) / D)

def feats(Xu):
    x = Xu.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = len(x)
    d1 = np.diff(x, axis=1)                       # (n,63)
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]  # (n,62)
    m = x.mean(1, keepdims=True)
    sd = x.std(1, keepdims=True)
    cs = np.cumsum(x, axis=1)
    prev = np.concatenate([np.zeros((n, 1)), cs[:, :D - 8]], axis=1)
    m8 = (cs[:, 7:] - prev) / 8.0
    P = (x @ COS.T) ** 2 + (x @ SIN.T) ** 2       # (n,8)
    tot = P.sum(1)
    logP = np.log(P + 1e-9)
    best = P.argmax(1).astype(np.float64) + 1.0
    second = np.partition(P, -2, axis=1)[:, -2]
    ratio = second / (P.max(1) + 1e-30)
    safe = np.where(tot > 0, tot, 1.0)
    p = np.where(tot[:, None] > 0, P / safe[:, None], 0.0)
    ent = -(p * np.log(p + 1e-12)).sum(1)
    den = ((x - m) ** 2).sum(1)
    num = ((x[:, 1:] - m) * (x[:, :-1] - m)).sum(1)
    ac = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    zc = ((d1[:, 1:] > 0) != (d1[:, :-1] > 0)).sum(1).astype(np.float64)
    cnt = (np.abs(x - m) > 3.0 * sd).sum(1).astype(np.float64)
    return np.column_stack([
        m[:, 0], sd[:, 0], x.min(1), x.max(1), x.max(1) - x.min(1),
        np.abs(d1).mean(1), np.abs(d1).max(1), np.abs(d2).max(1),
        x[:, :16].mean(1) - x[:, 48:].mean(1),
        np.abs(x[:, 7:] - m8).max(1), cnt, zc, ac,
        logP, best, ratio, ent,
    ])

def fit(Xf, y):
    mu = Xf.mean(0).astype(np.float32).astype(np.float64)
    s = Xf.std(0).astype(np.float32).astype(np.float64)
    s = np.where(s > 0, s, 1.0)
    Z = (Xf - mu) / s
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float64)
    b1 = np.zeros(H); W2 = (rng.uniform(-1, 1, (H, 2)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(2)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            a = np.maximum(S, 0)
            o = a @ W2 + b2
            o = o - o.max(1, keepdims=True)
            Pp = np.exp(o); Pp /= Pp.sum(1, keepdims=True)
            Pp[np.arange(len(yy)), yy] -= 1.0
            g = Pp / len(yy)
            ga = (g @ W2.T) * (S > 0)
            grads = [z.T @ ga + L2 * W1, ga.sum(0), a.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p_, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p_ -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    # round to inference precision so tuning and export agree exactly
    params = [p.astype(np.float32).astype(np.float64) for p in params]
    return mu, s, params

def margins(Xf, mu, s, params):
    Z = (Xf - mu) / s
    W1, b1, W2, b2 = params
    a = np.maximum(Z @ W1 + b1, 0)
    o = a @ W2 + b2
    return o[:, 1] - o[:, 0]

def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Xf = feats(X)
    # tune the decision threshold on the tuning split (last 20% of train.in, file order)
    cut = (len(Xf) * 4) // 5
    mu, s, params = fit(Xf[:cut], y[:cut])
    mg = margins(Xf[cut:], mu, s, params[0] if False else params)
    cands = np.concatenate([[-1e18], np.unique(mg)])
    best_acc, thr = -1.0, 0.0
    for c in cands:
        acc = float(((mg > c).astype(np.int64) == y[cut:]).mean())
        if acc > best_acc:
            best_acc, thr = acc, float(c)
    # final training on all of train.in with the tuned threshold
    mu, s, params = fit(Xf, y)
    W1, b1, W2, b2 = params
    out = struct.pack("<4i", MAGIC, F, H, 2)
    out += mu.astype("<f4").tobytes() + s.astype("<f4").tobytes()
    out += COS.astype("<f4").tobytes() + SIN.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += struct.pack("<f", thr)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anofeat-mlp inference: ./infer weights.bin in.rec N
 * Recomputes the 24 anomaly features (same definitions as train.py, using the stored trig
 * tables), standardizes, runs a small ReLU MLP, and outputs class 1 iff logit1-logit0 > thr.
 * Weights: int32 magic 0x41463131, F, H, C; float32 mu[F], sd[F], cosT[512], sinT[512],
 * W1[F*H], b1[H], W2[H*C], b2[C], thr. */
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

#define D 64
#define KK 8

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41463131) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || F < 1 || F > 64 || H < 0 || H > 256 ||
        nw != 16 + 4L * (2L * F + 2L * KK * D + (long)F * H + H + (long)H * C + C + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + F;
    const float *cosT = sd + F, *sinT = cosT + KK * D;
    const float *W1 = sinT + KK * D, *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    float thr; memcpy(&thr, b2 + C, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    double *z = malloc(sizeof(double) * F);
    double *a = malloc(sizeof(double) * (H ? H : 1));
    double o[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *b = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double xx[D];
        double mean = 0, var = 0, mn = 1e9, mx = -1e9;
        for (int j = 0; j < D; j++) {
            xx[j] = b[j] * (8.0 / 255.0) - 4.0;
            mean += xx[j];
            if (xx[j] < mn) mn = xx[j];
            if (xx[j] > mx) mx = xx[j];
        }
        mean /= D;
        for (int j = 0; j < D; j++) var += (xx[j] - mean) * (xx[j] - mean);
        double sdv = sqrt(var / D);
        double d1[D - 1], d2[D - 2];
        double mabs1 = 0, xabs1 = 0, xabs2 = 0;
        for (int j = 0; j < D - 1; j++) {
            d1[j] = xx[j + 1] - xx[j];
            double v = fabs(d1[j]); mabs1 += v; if (v > xabs1) xabs1 = v;
        }
        mabs1 /= (D - 1);
        for (int j = 0; j < D - 2; j++) {
            d2[j] = xx[j + 2] - 2.0 * xx[j + 1] + xx[j];
            double v = fabs(d2[j]); if (v > xabs2) xabs2 = v;
        }
        double sh = 0, sh2 = 0;
        for (int j = 0; j < 16; j++) { sh += xx[j]; sh2 += xx[48 + j]; }
        double shift = sh / 16.0 - sh2 / 16.0;
        double wsum = 0, rollmax = 0;
        for (int j = 0; j < 8; j++) wsum += xx[j];
        for (int t = 7; t < D; t++) {
            if (t > 7) wsum += xx[t] - xx[t - 8];
            double r = fabs(xx[t] - wsum / 8.0);
            if (r > rollmax) rollmax = r;
        }
        int cnt = 0, zc = 0;
        for (int j = 0; j < D; j++) if (fabs(xx[j] - mean) > 3.0 * sdv) cnt++;
        for (int j = 0; j < D - 2; j++) if ((d1[j] > 0) != (d1[j + 1] > 0)) zc++;
        double num = 0, den = 0;
        for (int j = 0; j < D; j++) {
            den += (xx[j] - mean) * (xx[j] - mean);
            if (j < D - 1) num += (xx[j] - mean) * (xx[j + 1] - mean);
        }
        double ac = den > 0 ? num / den : 0.0;
        double P[KK], tot = 0, top1 = -1, top2 = -1;
        int bestk = 0;
        for (int kk = 0; kk < KK; kk++) {
            double pc = 0, ps = 0;
            const float *ct = cosT + kk * D, *st = sinT + kk * D;
            for (int j = 0; j < D; j++) { pc += xx[j] * ct[j]; ps += xx[j] * st[j]; }
            P[kk] = pc * pc + ps * ps;
            tot += P[kk];
            if (P[kk] > top1) { top2 = top1; top1 = P[kk]; bestk = kk; }
            else if (P[kk] > top2) top2 = P[kk];
        }
        double ent = 0;
        if (tot > 0)
            for (int kk = 0; kk < KK; kk++) {
                double p = P[kk] / tot;
                ent -= p * log(p + 1e-12);
            }
        int e = 0;
        f[e++] = mean; f[e++] = sdv; f[e++] = mn; f[e++] = mx; f[e++] = mx - mn;
        f[e++] = mabs1; f[e++] = xabs1; f[e++] = xabs2; f[e++] = shift;
        f[e++] = rollmax; f[e++] = (double)cnt; f[e++] = (double)zc; f[e++] = ac;
        for (int kk = 0; kk < KK; kk++) f[e++] = log(P[kk] + 1e-9);
        f[e++] = (double)(bestk + 1);
        f[e++] = top2 / (top1 + 1e-30);
        f[e++] = ent;
        for (int j = 0; j < F; j++) {
            double s = sd[j] > 0 ? sd[j] : 1.0f;
            z[j] = (f[j] - mu[j]) / s;
        }
        for (int w = 0; w < H; w++) {
            double s = b1[w];
            for (int j = 0; j < F; j++) s += z[j] * W1[(long)j * H + w];
            a[w] = s > 0 ? s : 0;
        }
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int w = 0; w < H; w++) s += a[w] * W2[(long)w * C + c];
            o[c] = s;
        }
        unsigned char cls = (o[1] - o[0]) > (double)thr ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```