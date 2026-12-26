```hypothesis
Family: label-anofeat-mlp — handcrafted time-series anomaly features (mean/std, first/second differences, linear-trend residual, split-mean shift, half-window zero-crossing asymmetry, distance to 4-neighbour median, quarter-mean/std spread) computed from the 64 decoded bytes, standardized, then a small ReLU MLP (H=16) trained with weighted Adam.
Why: the three injected anomaly types (spike, level shift, frequency change) each have a nearly direct feature: max|d2|/median-distance for spikes, split-mean diff for level shifts, zero-crossing asymmetry for frequency changes. A linear model on raw byte tables (label-linear) must learn these shapes from scratch per byte position; explicit features should generalize better at a fraction of the inference cost (~1-2k instr/item vs 493k for feat-mlp).
Failure signal: dev accuracy at or below label-linear's 0.9595, or features saturating near the majority floor (0.895) would show the features miss the injected anomaly modes.
```

```python
"""Anomaly handcrafted features + small ReLU MLP (label-anofeat-mlp).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features are computed from the 64 decoded bytes, z-scored with training stats, then an H=16 ReLU MLP is
trained with class-weighted Adam (lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n))).
Weights: int32 magic 0x414E4631, F, H, C; float32 mu[F], inv[F], W1[F][W], b1[W]; if H: W2[H][C], b2[C] (W=H or C)."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n = X.shape[0]
    dx = X[:, 1:] - X[:, :-1]
    d2 = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]
    tc = np.arange(64) - 31.5
    b = (X * tc).sum(1) / (tc * tc).sum()
    a = X.mean(1)
    resid = X - (a[:, None] + b[:, None] * tc)
    cs = np.cumsum(X, axis=1)
    tot = cs[:, -1]
    spl = np.max([np.abs(cs[:, s - 1] / s - (tot - cs[:, s - 1]) / (64 - s))
                  for s in range(4, 64, 4)], axis=0)
    neg = dx[:, 1:] * dx[:, :-1] < 0
    zcA = neg[:, :31].sum(1)
    zcB = neg[:, 31:].sum(1)
    w = X[:, 2:62]
    nb = np.stack([X[:, 0:60], X[:, 1:61], X[:, 3:63], X[:, 4:64]], axis=0)
    med = (nb.sum(0) - nb.max(0) - nb.min(0)) / 2.0
    f10 = np.abs(w - med).max(1)
    q = X.reshape(n, 4, 16)
    qm, qs = q.mean(2), q.std(2)
    return np.stack([X.mean(1), X.std(1), np.abs(dx).mean(1), np.abs(dx).max(1),
                     np.abs(d2).max(1), np.abs(resid).max(1), resid.std(1), spl,
                     np.abs(zcA - zcB), (zcA + zcB).astype(np.float64),
                     f10, qm.max(1) - qm.min(1), qs.max(1) - qs.min(1)], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X.astype(np.float64)).shape[1]
    Fv = feats(X.astype(np.float64))
    mu = Fv.mean(0)
    sd = Fv.std(0)
    sd[sd == 0] = 1.0
    inv = (1.0 / sd).astype(np.float32)
    Z = ((Fv - mu) / sd).astype(np.float32)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    wpos = (y == 0).sum() / max(1, (y == 1).sum())
    sw = np.where(y == 1, wpos, 1.0)
    sw = (sw / sw.sum()).astype(np.float32)
    Y = np.eye(C, dtype=np.float32)[y]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], Y[idx], sw[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                return P
            P = sg(h @ W2 + b2)
            g = ((P - yy) * ww[:, None]).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Anomaly features + small ReLU MLP: ./infer weights.bin in.rec N
 * Input records are 64 bytes (decoded x = b*8/255 - 4). Output: one byte, the argmax class (first max wins).
 * Format: int32 magic 0x414E4631, F, H, C; float32 mu[F], inv[F], W1[F][W], b1[W]; if H: W2[H][C], b2[C]. */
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
#define NF 13

static void features(const unsigned char *bytes, double *f) {
    double x[D], dx[D - 1], d2[D - 2], cs[D];
    double sum = 0.0;
    for (int i = 0; i < D; i++) { x[i] = bytes[i] * (8.0 / 255.0) - 4.0; sum += x[i]; }
    double mean = sum / D;
    for (int i = 0; i < D - 1; i++) dx[i] = x[i + 1] - x[i];
    for (int i = 0; i < D - 2; i++) d2[i] = x[i + 2] - 2.0 * x[i + 1] + x[i];
    double var = 0.0, mabs = 0.0, mx1 = 0.0, mx2 = 0.0;
    double bnum = 0.0, bden = 0.0;
    for (int i = 0; i < D; i++) {
        double dv = x[i] - mean;
        var += dv * dv;
        double tc = i - 31.5;
        bnum += x[i] * tc; bden += tc * tc;
    }
    for (int i = 0; i < D - 1; i++) {
        double a = fabs(dx[i]); if (a > mabs) mabs = a;
    }
    for (int i = 0; i < D - 2; i++) {
        double a = fabs(d2[i]); if (a > mx2) mx2 = a;
    }
    double b = bnum / bden;
    double rmax = 0.0, rvar = 0.0;
    for (int i = 0; i < D; i++) {
        double r = x[i] - (mean + b * (i - 31.5));
        rvar += r * r;
        double ar = fabs(r); if (ar > rmax) rmax = ar;
    }
    double run = 0.0, spl = 0.0, tot;
    for (int i = 0; i < D; i++) { run += x[i]; cs[i] = run; }
    tot = cs[D - 1];
    for (int s = 4; s < D; s += 4) {
        double df = fabs(cs[s - 1] / s - (tot - cs[s - 1]) / (D - s));
        if (df > spl) spl = df;
    }
    int zcA = 0, zcB = 0;
    for (int i = 0; i < D - 2; i++) {
        if (dx[i] * dx[i + 1] < 0) { if (i <= 30) zcA++; else zcB++; }
    }
    double f10 = 0.0;
    for (int i = 2; i <= D - 3; i++) {
        double a = x[i - 2], bq = x[i - 1], c = x[i + 1], e = x[i + 2];
        double mx = a, mn = a;
        if (bq > mx) mx = bq; if (bq < mn) mn = bq;
        if (c > mx) mx = c; if (c < mn) mn = c;
        if (e > mx) mx = e; if (e < mn) mn = e;
        double med = (a + bq + c + e - mx - mn) / 2.0;
        double dv = fabs(x[i] - med); if (dv > f10) f10 = dv;
    }
    double qm[4], qs[4], qmx = -1e30, qmn = 1e30, smx = -1e30, smn = 1e30;
    for (int q = 0; q < 4; q++) {
        double s2 = 0.0, sq = 0.0;
        for (int i = 0; i < 16; i++) { s2 += x[q * 16 + i]; sq += x[q * 16 + i] * x[q * 16 + i]; }
        qm[q] = s2 / 16;
        double mv = sq / 16 - qm[q] * qm[q];
        qs[q] = mv > 0 ? sqrt(mv) : 0.0;
        if (qm[q] > qmx) qmx = qm[q]; if (qm[q] < qmn) qmn = qm[q];
        if (qs[q] > smx) smx = qs[q]; if (qs[q] < smn) smn = qs[q];
    }
    f[0] = mean;
    f[1] = sqrt(var / D);
    f[2] = mabs / (D - 1);
    f[3] = mx1 = mabs; /* mean-abs and max-abs of dx both from loop above: fix below */
    /* recompute mean |dx| */
    double sabs = 0.0;
    for (int i = 0; i < D - 1; i++) sabs += fabs(dx[i]);
    f[2] = sabs / (D - 1);
    f[3] = mabs;
    f[4] = mx2;
    f[5] = rmax;
    f[6] = sqrt(rvar / D);
    f[7] = spl;
    f[8] = (double)(zcA > zcB ? zcA - zcB : zcB - zcA);
    f[9] = (double)(zcA + zcB);
    f[10] = f10;
    f[11] = qmx - qmn;
    f[12] = smx - smn;
    (void)mx1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (F != NF || F < 1 || H < 0 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *inv = mu + F;
    const float *W1 = inv + F, *b1 = W1 + (long)F * W;
    const float *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    float acc[W], s[C];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int w = 0; w < W; w++) {
            double a = b1[w];
            for (int j = 0; j < F; j++) a += (f[j] - mu[j]) * inv[j] * W1[(long)j * W + w];
            acc[w] = (float)a;
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```