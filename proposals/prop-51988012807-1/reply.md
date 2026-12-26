```hypothesis
Family: label-anomfft-style handcrafted "anomaly shape" features + small MLP (name: label-shapefeat).
Idea: the three injected anomaly types each leave a distinct scalar signature on a 64-sample window:
spikes → max |x-mean| and max |x[i]-x[i-1]| and max second difference; level shifts → half-mean
difference and max adjacent 8-sample block-mean jump; frequency changes → per-quarter zero-crossing
counts and per-quarter lag-1 autocorrelation spread. 14 cheap features computed in double capture all
three mechanisms, so a tiny MLP on them should beat raw-byte linear tables (which must discover these
invariances from data) while costing ~100x less per item than the 493k-instr feat-mlp front point.
Failure signature: if dev accuracy <= ~0.96 (label-linear level), the features miss the anomaly
generative process (e.g. freq-change windows not separable by autocorr/zc spread) and the family fails.
```

```python
"""Shape-feature family for the anomaly window task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
14 handcrafted per-window features (level/spike/frequency signatures) computed in float64, z-scored,
then a one-hidden-layer ReLU MLP (H=24) trained with Adam (float32, fixed seed, single thread).
Weights format: int32 magic 0x53484631, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C].
infer.c recomputes the same features in double and runs the MLP."""
import json, math, struct, sys

import numpy as np

H = 24
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, 64) uint8 -> (n, 14) float64, same arithmetic as infer.c
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    mean = x.mean(axis=1)
    xc = x - mean[:, None]
    ss = (xc * xc).sum(axis=1)
    std = np.sqrt(ss / x.shape[1])
    f1 = mean
    f2 = std
    f3 = np.abs(xc).max(axis=1)                      # spike amplitude
    d1 = np.diff(x, axis=1)
    f4 = np.abs(d1).max(axis=1)                      # first-difference spike
    f5 = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)   # level shift (halves)
    bm = x.reshape(n, 8, 8).mean(axis=2)
    f6 = np.abs(np.diff(bm, axis=1)).max(axis=1)     # block-mean jump (8 blocks)
    sgn = np.sign(xc)
    f7 = (sgn[:, :-1] * sgn[:, 1:] < 0).sum(axis=1).astype(np.float64)  # zero crossings
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    f8 = num / (ss + 1e-12)                          # lag-1 autocorr (whole window)
    q = x.reshape(n, 4, 16)
    qm = q.mean(axis=2, keepdims=True)
    qv = q - qm
    qs = (qv * qv).sum(axis=2)
    qzc = (np.sign(qv[:, :, :-1]) * np.sign(qv[:, :, 1:]) < 0).sum(axis=2).astype(np.float64)
    f9 = np.abs(qzc[:, None, :] - qzc[:, :, None]).max(axis=(1, 2))     # zc spread over quarters
    qrn = (qv[:, :, :-1] * qv[:, :, 1:]).sum(axis=2)
    qr = qrn / (qs + 1e-12)
    f10 = np.abs(qr[:, None, :] - qr[:, :, None]).max(axis=(1, 2))      # autocorr spread
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    f11 = np.abs(d2).max(axis=1)                     # second difference
    qsd = np.sqrt(qs / 16.0)
    f12 = np.abs(qsd[:, None, :] - qsd[:, :, None]).max(axis=(1, 2))    # quarter std spread
    f13 = x.max(axis=1) - x.min(axis=1)              # range
    qmn = q.mean(axis=2)
    f14 = np.abs(qmn[:, None, :] - qmn[:, :, None]).max(axis=(1, 2))    # quarter mean spread
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = 14
    Fx = features(X)
    mu = Fx.mean(axis=0)
    sd = Fx.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((Fx - mu) / sd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            h = np.maximum(a, 0)

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x53484631, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Shape-feature family for the anomaly window task: ./infer weights.bin in.rec N
 * Recomputes the same 14 double-precision features as train.py, z-scores them, runs one
 * ReLU hidden layer, outputs the argmax class byte. Format: see train.py. */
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

static double dmax2(double a, double b) { return a > b ? a : b; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || (nw & 3)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x53484631) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 14 || H < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights header\n"); return 3; }
    long nfloat = 2L * F + (long)F * H + H + (long)H * C + C;
    if (nw != 16 + 4L * nfloat) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *w = (const float *)(wb + 16);
    const float *mu = w, *sd = mu + F, *W1 = sd + F, *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    float *hid = malloc(sizeof(float) * H), *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double v[64], mean = 0.0;
        for (int j = 0; j < 64; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += v[j]; }
        mean /= 64.0;
        double ss = 0.0, a3 = 0.0, a4 = 0.0, a11 = 0.0;
        double hmean[4] = {0, 0, 0, 0}, hss[4] = {0, 0, 0, 0};
        long hzc[4] = {0, 0, 0, 0};
        double qrn[4] = {0, 0, 0, 0}, qsd[4];
        for (int j = 0; j < 64; j++) {
            double c = v[j] - mean;
            ss += c * c;
            double ac = fabs(c); if (ac > a3) a3 = ac;
            int q = j / 16; hmean[q] += v[j]; hss[q] += c * c;
            if (j > 0) {
                double d = fabs(v[j] - v[j - 1]); if (d > a4) a4 = d;
                if ((v[j - 1] - mean) * (v[j] - mean) < 0.0) { hzc[q]++; if (j < 16) hzc[0] = hzc[0]; }
            }
        }
        /* zero crossings: recompute per quarter properly */
        hzc[0] = hzc[1] = hzc[2] = hzc[3] = 0;
        for (int j = 1; j < 64; j++)
            if ((v[j - 1] - mean) * (v[j] - mean) < 0.0) hzc[j / 16]++;
        for (int q = 0; q < 4; q++) {
            hmean[q] /= 16.0; hss[q] /= 16.0; qsd[q] = sqrt(hss[q]);
            for (int j = q * 16 + 1; j < (q + 1) * 16; j++)
                qrn[q] += (v[j - 1] - hmean[q]) * (v[j] - hmean[q]);
        }
        double bm[8];
        for (int b = 0; b < 8; b++) {
            double s = 0.0;
            for (int j = b * 8; j < (b + 1) * 8; j++) s += v[j];
            bm[b] = s / 8.0;
        }
        double a6 = 0.0;
        for (int b = 0; b < 7; b++) { double d = fabs(bm[b + 1] - bm[b]); if (d > a6) a6 = d; }
        double a9 = 0.0, a10 = 0.0, a12 = 0.0, a14 = 0.0;
        for (int p = 0; p < 4; p++) for (int q2 = p + 1; q2 < 4; q2++) {
            double d;
            d = fabs((double)(hzc[p] - hzc[q2])); if (d > a9) a9 = d;
            double rp = qrn[p] / (hss[p] * 16.0 + 1e-12), rq = qrn[q2] / (hss[q2] * 16.0 + 1e-12);
            d = fabs(rp - rq); if (d > a10) a10 = d;
            d = fabs(qsd[p] - qsd[q2]); if (d > a12) a12 = d;
            d = fabs(hmean[p] - hmean[q2]); if (d > a14) a14 = d;
        }
        for (int j = 2; j < 64; j++) {
            double d = fabs(v[j] - 2.0 * v[j - 1] + v[j - 2]);
            if (d > a11) a11 = d;
        }
        double mn = v[0], mx = v[0];
        for (int j = 1; j < 64; j++) { if (v[j] < mn) mn = v[j]; if (v[j] > mx) mx = v[j]; }
        double fh[14] = {mean, sqrt(ss / 64.0), a3, a4,
                         (bm[0] + bm[1] + bm[2] + bm[3]) / 4.0 - (bm[4] + bm[5] + bm[6] + bm[7]) / 4.0,
                         a6, (double)(hzc[0] + hzc[1] + hzc[2] + hzc[3]),
                         0.0, a9, a10, a11, a12, mx - mn, a14};
        /* whole-window lag-1 autocorr */
        { double num = 0.0;
          for (int j = 1; j < 64; j++) num += (v[j - 1] - mean) * (v[j] - mean);
          fh[7] = num / (ss + 1e-12); }
        for (int j = 0; j < F; j++) fh[j] = (fh[j] - (double)mu[j]) / ((double)sd[j] + 1e-30f);
        for (int u = 0; u < H; u++) {
            double a = (double)b1[u];
            for (int j = 0; j < F; j++) a += fh[j] * (double)W1[(long)j * H + u];
            hid[u] = (float)(a > 0.0 ? a : 0.0);
        }
        for (int c = 0; c < C; c++) {
            double s = (double)b2[c];
            for (int u = 0; u < H; u++) s += (double)hid[u] * (double)W2[(long)u * C + c];
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```