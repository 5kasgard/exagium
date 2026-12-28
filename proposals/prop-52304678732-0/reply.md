```hypothesis
Family: anomfeat-mlp — a hand-crafted anomaly-feature MLP. Instead of learning from raw bytes, extract 16 cheap
interpretable features per 64-sample window (global stats, max/mean |deviation|, first/second differences, half-window
and block mean shifts for level changes, zero-crossing counts and |diff|-energy asymmetry between halves for frequency
changes, and max |residual| plus outlier count against a 5-tap smoothed baseline for spikes). A 16→24→2 ReLU MLP with
class-weighted cross-entropy, plus a class-1 logit offset tuned on the tuning split (last 20% of train), should
separate all three anomaly types far better than a linear table on raw bytes, at a few thousand instructions per item.
Failure mode: if dev accuracy ≤ label-linear's (~0.95) or the C feature code drifts from the Python one (mismatched
weights-size or accuracy collapse), the family does not work.
```

```python
"""anomfeat-mlp: hand-crafted anomaly features + small ReLU MLP for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (16): mean, sd, max|dev|, mean|dev|, max|d1|, max|d2|, mean|d2|, half-mean shift, quarter-mean shift,
max 8-block mean shift, max 16-block mean shift, zero-crossings, zc half asymmetry, |d1| energy half asymmetry,
max residual vs 5-tap smooth, residual outlier count. Weights: int32 magic 0x314D4641, F, H, C; float32 mu[F],
sd[F], W1[F*H], b1[H], W2[H*C], b2[C]; b2[1] includes the tuning-split logit offset."""
import json, math, struct, sys

import numpy as np

H = 24
SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 120
PW = 4.0
MAGIC = 0x314D4641


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    n = X.shape[0]
    m = X.mean(1, keepdims=True)
    dev = X - m
    sd = np.sqrt((dev * dev).mean(1))
    d = np.diff(X, axis=1)                      # (n,63)
    dd = np.diff(d, axis=1)                     # (n,62)
    b8 = X.reshape(n, 8, 8).mean(2)
    b16 = X.reshape(n, 4, 16).mean(2)
    sgn = np.sign(dev)
    zc = (sgn[:, 1:] * sgn[:, :-1]) < 0         # (n,63)
    sm = (X[:, :-4] + 2 * X[:, 1:-3] + 2 * X[:, 2:-2] + 2 * X[:, 3:-1] + X[:, 4:]) / 8.0  # (n,60), centred 2..61
    r = X[:, 2:-2] - sm
    rs = r.std(1)
    cols = [
        m[:, 0],
        sd,
        np.abs(dev).max(1),
        np.abs(dev).mean(1),
        np.abs(d).max(1),
        np.abs(dd).max(1),
        np.abs(dd).mean(1),
        np.abs(X[:, 32:].mean(1) - X[:, :32].mean(1)),
        np.abs(X[:, 48:].mean(1) - X[:, :16].mean(1)),
        np.abs(b8 - m).max(1),
        np.abs(b16 - m).max(1),
        zc.sum(1).astype(np.float64),
        np.abs(zc[:, :31].sum(1) - zc[:, 31:].sum(1)).astype(np.float64),
        np.abs(np.abs(d)[:, :31].sum(1) - np.abs(d)[:, 31:].sum(1)),
        np.abs(r).max(1),
        (np.abs(r) > 3 * rs[:, None]).sum(1).astype(np.float64),
    ]
    return np.stack(cols, axis=1)               # (n,16)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    F = feats(X)
    mu = F.mean(0)
    sdv = F.std(0)
    sdv[sdv < 1e-9] = 1.0
    Z = ((F - mu) / sdv).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F.shape[1], H)) * math.sqrt(6.0 / F.shape[1])).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    sw = np.where(y == 1, PW, 1.0).astype(np.float64)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], sw[idx]
            S = z @ W1 + b1
            h = np.maximum(S, 0)
            L = h @ W2 + b2
            L = L - L.max(axis=1, keepdims=True)
            P = np.exp(L)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P * ww[:, None] / ww.sum()).astype(np.float32)
            gh = (g @ W2.T) * (S > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mv, vv = state[i]
                mv *= 0.9; mv += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (mv / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    # class-1 logit offset tuned on the tuning split (last 20% of train, file order)
    ti = (n * 4) // 5
    Zt = Z[ti:]
    ht = np.maximum(Zt @ W1 + b1, 0)
    st = ht @ W2 + b2
    base = st[:, 1] - st[:, 0]
    yt = (y[ti:] == 1)
    best_off, best_acc = 0.0, ((base > 0) == yt).mean()
    for k in range(-12, 13):
        off = k * 0.25
        acc = ((base + off > 0) == yt).mean()
        if acc > best_acc:
            best_off, best_acc = off, acc
    b2[1] += best_off
    out = struct.pack("<4i", MAGIC, F.shape[1], H, C)
    out += mu.astype("<f4").tobytes() + sdv.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anomfeat-mlp: ./infer weights.bin in.rec N
 * 16 hand-crafted features per 64-byte window, then a small ReLU MLP. Output: one byte, argmax class.
 * Format: int32 magic 0x314D4641, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 16

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double fabsd(double v) { return v < 0 ? -v : v; }

static void features(const unsigned char *xb, double *f) {
    double x[D], dev[D], d[D - 1], dd[D - 2], sm[D - 4], r[D - 4];
    double m = 0, sd = 0;
    for (int i = 0; i < D; i++) { x[i] = (double)xb[i]; m += x[i]; }
    m /= D;
    for (int i = 0; i < D; i++) dev[i] = x[i] - m;
    for (int i = 0; i < D; i++) sd += dev[i] * dev[i];
    sd = sqrt(sd / D);
    for (int i = 0; i < D - 1; i++) d[i] = x[i + 1] - x[i];
    for (int i = 0; i < D - 2; i++) dd[i] = d[i + 1] - d[i];
    double m1 = 0, m2 = 0, m3 = 0, m4 = 0, m5 = 0, m6 = 0;
    for (int i = 0; i < 16; i++) { m1 += x[i]; m2 += x[16 + i]; m3 += x[32 + i]; m4 += x[48 + i]; }
    m1 /= 16; m2 /= 16; m3 /= 16; m4 /= 16;
    m5 = (m3 + m4) / 2; m6 = m1;
    double b8max = 0, b16max = 0;
    for (int b = 0; b < 8; b++) {
        double s = 0;
        for (int i = 0; i < 8; i++) s += x[b * 8 + i];
        double a = fabsd(s / 8 - m);
        if (a > b8max) b8max = a;
    }
    for (int b = 0; b < 4; b++) {
        double s = 0;
        for (int i = 0; i < 16; i++) s += x[b * 16 + i];
        double a = fabsd(s / 16 - m);
        if (a > b16max) b16max = a;
    }
    int zc = 0, zc1 = 0, zc2 = 0;
    for (int p = 0; p < D - 1; p++) {
        if (dev[p] * dev[p + 1] < 0) { zc++; if (p < 31) zc1++; else zc2++; }
    }
    double e1 = 0, e2 = 0;
    for (int p = 0; p < D - 1; p++) {
        double a = fabsd(d[p]);
        if (p < 31) e1 += a; else e2 += a;
    }
    for (int i = 0; i < D - 4; i++) {
        sm[i] = (x[i] + 2 * x[i + 1] + 2 * x[i + 2] + 2 * x[i + 3] + x[i + 4]) / 8.0;
        r[i] = x[i + 2] - sm[i];
    }
    double rs = 0, rmax = 0, d1max = 0, d2max = 0, d2sum = 0, devmean = 0, devmax = 0;
    for (int i = 0; i < D - 4; i++) rs += r[i] * r[i];
    rs = sqrt(rs / (D - 4));
    for (int i = 0; i < D - 4; i++) {
        double a = fabsd(r[i]);
        if (a > rmax) rmax = a;
    }
    int rcount = 0;
    for (int i = 0; i < D - 4; i++) if (fabsd(r[i]) > 3 * rs) rcount++;
    for (int i = 0; i < D - 1; i++) { double a = fabsd(d[i]); if (a > d1max) d1max = a; }
    for (int i = 0; i < D - 2; i++) { double a = fabsd(dd[i]); if (a > d2max) d2max = a; d2sum += a; }
    for (int i = 0; i < D; i++) { double a = fabsd(dev[i]); devmean += a; if (a > devmax) devmax = a; }
    devmean /= D;
    f[0] = m; f[1] = sd; f[2] = devmax; f[3] = devmean;
    f[4] = d1max; f[5] = d2max; f[6] = d2sum / (D - 2);
    f[7] = fabsd(m5 - m6); f[8] = fabsd(m4 - m1);
    f[9] = b8max; f[10] = b16max;
    f[11] = (double)zc; f[12] = (double)(zc1 > zc2 ? zc1 - zc2 : zc2 - zc1);
    f[13] = fabsd(e1 - e2);
    f[14] = rmax; f[15] = (double)rcount;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]);
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, F, Hh, C;
    memcpy(&mg, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&Hh, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (mg != 0x314D4641 || F != NF || Hh < 1 || Hh > 1024 || C != 2) { fprintf(stderr, "bad weights\n"); return 3; }
    long need = 16 + 4L * (2 * F + (long)F * Hh + Hh + (long)Hh * C + C);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sdv = mu + F;
    const float *W1 = sdv + F, *b1 = W1 + (long)F * Hh, *W2 = b1 + Hh, *b2 = W2 + (long)Hh * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;
    double f[NF], z[NF], h[1024];
    unsigned char ob[1];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(x + pos + 4, f);
        pos += 4 + k;
        for (int j = 0; j < NF; j++) {
            double s = (double)sdv[j];
            z[j] = (f[j] - (double)mu[j]) / (s < 1e-9 ? 1.0 : s);
        }
        for (int u = 0; u < Hh; u++) {
            double a = (double)b1[u];
            const float *w = W1 + (long)u;         /* W1 is F-major: W1[j*Hh+u] */
            for (int j = 0; j < NF; j++) a += z[j] * (double)w[j * Hh];
            h[u] = a > 0 ? a : 0;
        }
        double s0 = (double)b2[0], s1 = (double)b2[1];
        for (int u = 0; u < Hh; u++) {
            s0 += h[u] * (double)W2[(long)u * C];
            s1 += h[u] * (double)W2[(long)u * C + 1];
        }
        ob[0] = s1 > s0 ? 1 : 0;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```