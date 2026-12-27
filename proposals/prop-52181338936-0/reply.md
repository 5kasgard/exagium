```hypothesis
Family: anofeat-mlp — handcrafted anomaly features (level-shift CUSUM, spike residual vs local mean, high-frequency energy, segment-mean deviation, lag-1 autocorr, diff stats) fed to a small ReLU MLP.
Why: the three injected anomaly types (spike, level shift, frequency change) each have a nearly monotone scalar signature, so ~13 cheap features separate them far better than 64 raw ordinal bytes through a generic linear table (label-linear ~0.96). feat-mlp reached 0.986 but at 494k instr/item; featmlp hit 0.9805 at 10088 — our features are far cheaper (~2-4k instr/item) since C computes 13 scalars instead of a big table lookup over 64 bytes.
Failure mode: if dev accuracy stays <= label-linear (~0.959) or features mismatch between train.py and infer.c (size/NaN bugs), the family does not work; the checkpoint is beating 0.959 at lower cost than 2394 instr/item.
```
```python
"""anofeat-mlp: handcrafted anomaly features + small ReLU MLP for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features per 64-byte window (float y = b*8/255-4): mean, std, front-back mean gap, max |residual vs
local 5-tap mean (center excluded)|, mean/max |d1|, mean |d2|, |d1| mean / std, count |resid|>3sd,
max |prefix-suffix mean gap| (CUSUM) / std, lag-1 autocorr, max segment-mean deviation / std,
std of 3-tap high-pass residual. Weights file: int32 magic 0x41464D31, D, H, C; float32 mean[D], sd[D],
W1[D][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 150


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(y):
    n = len(y)
    mean = y.mean()
    std = y.std()
    sd = std if std > 0 else 1.0
    d1 = np.diff(y)
    d2 = np.diff(y, 2)
    f = [mean, std, y[:n // 4].mean() - y[3 * n // 4:].mean()]
    resid = np.empty(n)
    for i in range(n):
        lo, hi = max(i - 2, 0), min(i + 3, n)
        resid[i] = y[i] - (y[lo:hi].sum() - y[i]) / (hi - lo - 1)
    f.append(np.abs(resid).max())
    f.append(np.abs(d1).mean())
    f.append(np.abs(d1).max())
    f.append(np.abs(d2).mean())
    f.append(np.abs(d1).mean() / sd)
    f.append(float((np.abs(resid) > 3.0 * sd).sum()))
    cs = np.cumsum(y)
    t = np.arange(1, n, dtype=np.float64)
    pm = cs[:-1] / t
    sm = (cs[-1] - cs[:-1]) / (n - t)
    f.append(np.abs(pm - sm).max() / sd)
    if std > 0:
        f.append(float(np.corrcoef(y[:-1], y[1:])[0, 1]))
    else:
        f.append(0.0)
    seg = y.reshape(4, -1).mean(axis=1)
    f.append(np.abs(seg - mean).max() / sd)
    sm3 = (y[:-2] + y[1:-1] + y[2:]) / 3.0
    f.append((y[1:-1] - sm3).std())
    return np.array(f, dtype=np.float64)


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    L = card["input"]["bytes"]
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, L).astype(np.float64)
    X = X * 8.0 / 255.0 - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = np.stack([feats(row) for row in X])
    D = F.shape[1]
    mu, sg = F.mean(axis=0), F.std(axis=0)
    sg[sg == 0] = 1.0
    Z = ((F - mu) / sg).astype(np.float32)
    n = len(Z)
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
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x41464D31, D, H, C)
    out += mu.astype("<f4").tobytes() + sg.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anofeat-mlp: ./infer weights.bin in.rec N — computes 13 anomaly features per record,
 * normalizes, one hidden ReLU layer, argmax class. Weights format: see train.py. */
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

#define D 13
static void compute_feats(const unsigned char *xb, int n, double *f) {
    double y[4096];
    if (n > 4096) n = 4096;
    for (int i = 0; i < n; i++) y[i] = xb[i] * 8.0 / 255.0 - 4.0;
    double mean = 0; for (int i = 0; i < n; i++) mean += y[i]; mean /= n;
    double var = 0; for (int i = 0; i < n; i++) var += (y[i] - mean) * (y[i] - mean); var /= n;
    double std = sqrt(var), sd = std > 0 ? std : 1.0;
    int q = n / 4;
    double fm = 0, bm = 0;
    for (int i = 0; i < q; i++) { fm += y[i]; bm += y[n - q + i]; }
    f[0] = mean; f[1] = std; f[2] = fm / q - bm / q;
    double rmax = 0, rcnt = 0;
    for (int i = 0; i < n; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 3 > n ? n : i + 3;
        double s = 0; for (int j = lo; j < hi; j++) if (j != i) s += y[j];
        double r = y[i] - s / (hi - lo - 1);
        if (r < 0) r = -r;
        if (r > rmax) rmax = r;
        if (r > 3.0 * sd) rcnt += 1;
    }
    f[3] = rmax;
    double a1 = 0, a1m = 0, a2 = 0;
    for (int i = 0; i + 1 < n; i++) { double d = y[i + 1] - y[i]; double ad = d < 0 ? -d : d; a1 += ad; if (ad > a1m) a1m = ad; }
    a1 /= n - 1;
    for (int i = 0; i + 2 < n; i++) { double d = y[i + 2] - 2 * y[i + 1] + y[i]; if (d < 0) d = -d; a2 += d; }
    a2 /= n - 2;
    f[4] = a1; f[5] = a1m; f[6] = a2; f[7] = a1 / sd; f[8] = rcnt;
    double cs = 0, cmax = 0;
    for (int t = 1; t < n; t++) {
        cs += y[t - 1];
        double pm = cs / t, sm = ((mean * n) - cs) / (n - t);
        double g = pm - sm; if (g < 0) g = -g;
        if (g > cmax) cmax = g;
    }
    f[9] = cmax / sd;
    double sxy = 0, sx = 0, sy = 0, sxx = 0, syy = 0;
    for (int i = 0; i + 1 < n; i++) {
        double u = y[i], v = y[i + 1];
        sxy += u * v; sx += u; sy += v; sxx += u * u; syy += v * v;
    }
    int m = n - 1;
    double cov = sxy / m - (sx / m) * (sy / m);
    double vu = sxx / m - (sx / m) * (sx / m), vv = syy / m - (sy / m) * (sy / m);
    f[10] = (std > 0 && vu > 0 && vv > 0) ? cov / sqrt(vu * vv) : 0.0;
    double segmax = 0;
    for (int sgi = 0; sgi < 4; sgi++) {
        double smean = 0;
        for (int i = sgi * q; i < (sgi + 1) * q; i++) smean += y[i];
        smean /= q;
        double g = smean - mean; if (g < 0) g = -g;
        if (g > segmax) segmax = g;
    }
    f[11] = segmax / sd;
    double hv = 0, hm = 0;
    for (int i = 1; i + 1 < n; i++) {
        double r = y[i] - (y[i - 1] + y[i] + y[i + 1]) / 3.0;
        hv += r * r; hm += r;
    }
    int hc = n - 2;
    double hmu = hm / hc;
    double hvar = hv / hc - hmu * hmu;
    f[12] = hvar > 0 ? sqrt(hvar) : 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != D || C < 2 || C > 256 || H < 1 ||
        nw != 16 + 4L * (2L * d + (long)d * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sg = mu + d;
    const float *W1 = sg + d, *b1 = W1 + (long)d * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[D], a[4096];
    float hbuf[256], s[256];
    if (H > 256 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_feats(xi, (int)k, f);
        for (int u = 0; u < H; u++) {
            double z = b1[u];
            for (int j = 0; j < D; j++) z += ((f[j] - (double)mu[j]) / (double)sg[j]) * (double)W1[(long)j * H + u];
            a[u] = z;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            double hv = a[u] > 0.0 ? a[u] : 0.0;
            for (int c = 0; c < C; c++) s[c] += (float)(hv * (double)W2[(long)u * C + c]);
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```