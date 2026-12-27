```hypothesis
Family: anofeat-mlp — hand-built anomaly features + a small ReLU MLP.
Instead of learning per-byte tables from raw bytes (label-linear), I compute 13 cheap,
interpretable features per 64-sample window (mean, std, max deviation from the mean
and from a 5-tap moving average, first/second difference statistics, best split-point
mean shift, half-vs-half mean shift, spike count), z-score them with training stats,
and train a 16-unit ReLU MLP. These features directly target the three injected anomaly
types (spike → max-dev features, level shift → split/half features, frequency change →
difference-energy features), so a tiny network on 13 inputs should beat a 64-byte
linear table while costing far less at inference (~1-2k instructions/item, no per-byte
table lookups). Failure signature: if dev accuracy of the feature MLP does not exceed
label-linear's 0.9595, the features are missing the anomaly signal and the family fails.
```
```python
"""anofeat-mlp: 13 hand-crafted anomaly features + 16-unit ReLU MLP for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, single thread, numpy only)
Weights: int32 magic 0x31464E41, F, H, C; float64 mu[F], sd[F]; float32 W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x31464E41


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(v):
    """v: (n, 64) float64 sample values. Returns (n, 13) float64."""
    n, d = v.shape
    d1 = v[:, 1:] - v[:, :-1]                     # (n, d-1)
    d2 = d1[:, 1:] - d1[:, :-1]                   # (n, d-2)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(v, axis=1)], axis=1)  # (n, d+1)
    tot = cs[:, d:d + 1]
    k = np.arange(1, d, dtype=np.float64)
    pm = cs[:, 1:d] / k
    rm = (tot - cs[:, 1:d]) / (d - k)
    split = np.abs(pm - rm).max(axis=1)
    p = np.concatenate([v[:, :2], v, v[:, -2:]], axis=1)                   # (n, d+4)
    cs2 = np.concatenate([np.zeros((n, 1)), np.cumsum(p, axis=1)], axis=1) # (n, d+5)
    ma = (cs2[:, 5:d + 5] - cs2[:, 0:d]) / 5.0                             # (n, d)
    resid = np.abs(v - ma).max(axis=1)
    cnt = (np.abs(d1) > 1.5).sum(axis=1).astype(np.float64)
    half = np.abs(v[:, d // 2:].mean(axis=1) - v[:, :d // 2].mean(axis=1))
    return np.column_stack([
        v.mean(axis=1), v.std(axis=1), np.abs(v - v.mean(axis=1, keepdims=True)).max(axis=1),
        v.min(axis=1), v.max(axis=1),
        np.abs(d1).mean(axis=1), np.abs(d1).max(axis=1),
        np.abs(d2).mean(axis=1), np.abs(d2).max(axis=1),
        split, resid, cnt, half,
    ])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    Fraw = features(V)
    mu, sd = Fraw.mean(axis=0), Fraw.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = ((Fraw - mu) / sd).astype(np.float32)
    n, F = Z.shape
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
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            hmask = (a > 0)
            h = a * hmask
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * hmask
            grads = [z.T @ gh + L2 * W1, gh.sum(axis=0), h.T @ g + L2 * W2, g.sum(axis=0)]
            t += 1
            for i, (p_, gr) in enumerate(zip(params, grads)):
                m, v_ = state[i]
                m *= 0.9; m += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p_ -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anofeat-mlp: ./infer weights.bin in.rec N
 * 13 anomaly features per 64-byte window (must match train.py's features()), z-scored,
 * then a ReLU MLP. Output: one byte per record, the argmax class (first max wins). */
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

#define D 64
#define F 13

static void feats(const unsigned char *xb, double *f) {
    double v[D], d1[D - 1], d2[D - 2], cs[D + 1], cs2[D + 5], ma[D];
    double tot = 0, mean = 0, mabs1 = 0, mabs2 = 0, maxa1 = 0, maxa2 = 0;
    for (int i = 0; i < D; i++) { v[i] = xb[i] / 255.0 * 8.0 - 4.0; mean += v[i]; }
    mean /= D;
    cs[0] = 0;
    for (int i = 0; i < D; i++) { tot += v[i]; cs[i + 1] = tot; }
    double msq = 0, maxdev = 0, mn = v[0], mx = v[0];
    for (int i = 0; i < D; i++) {
        double dv = v[i] - mean; msq += dv * dv;
        double ad = dv < 0 ? -dv : dv; if (ad > maxdev) maxdev = ad;
        if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i];
    }
    double std = sqrt(msq / D);
    int cnt = 0;
    for (int i = 0; i < D - 1; i++) {
        d1[i] = v[i + 1] - v[i];
        double a = d1[i] < 0 ? -d1[i] : d1[i];
        mabs1 += a; if (a > maxa1) maxa1 = a;
        if (a > 1.5) cnt++;
    }
    mabs1 /= (D - 1);
    for (int i = 0; i < D - 2; i++) {
        d2[i] = d1[i + 1] - d1[i];
        double a = d2[i] < 0 ? -d2[i] : d2[i];
        mabs2 += a; if (a > maxa2) maxa2 = a;
    }
    mabs2 /= (D - 2);
    double split = 0;
    for (int k = 1; k < D; k++) {
        double pm = cs[k] / k, rm = (tot - cs[k]) / (D - k);
        double a = pm - rm; if (a < 0) a = -a;
        if (a > split) split = a;
    }
    /* moving average over 5 samples with edge padding */
    cs2[0] = 0; double t2 = 0;
    for (int i = 0; i < D + 4; i++) {
        double p = i < 2 ? v[0] : (i >= D + 2 ? v[D - 1] : v[i - 2]);
        t2 += p; cs2[i + 1] = t2;
    }
    double resid = 0;
    for (int i = 0; i < D; i++) {
        ma[i] = (cs2[i + 5] - cs2[i]) / 5.0;
        double a = v[i] - ma[i]; if (a < 0) a = -a;
        if (a > resid) resid = a;
    }
    double first = 0, second = 0;
    for (int i = 0; i < D / 2; i++) { first += v[i]; second += v[i + D / 2]; }
    first /= (D / 2); second /= (D / 2);
    double half = second - first; if (half < 0) half = -half;
    f[0] = mean; f[1] = std; f[2] = maxdev; f[3] = mn; f[4] = mx;
    f[5] = mabs1; f[6] = maxa1; f[7] = mabs2; f[8] = maxa2;
    f[9] = split; f[10] = resid; f[11] = (double)cnt; f[12] = half;
}

static double getd(const unsigned char *b, long off) { double x; memcpy(&x, b + off, 8); return x; }
static float getf(const unsigned char *b, long off) { float x; memcpy(&x, b + off, 4); return x; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    int32_t magic, Fs, Hs, Cs;
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, w, 4); memcpy(&Fs, w + 4, 4); memcpy(&Hs, w + 8, 4); memcpy(&Cs, w + 12, 4);
    if (magic != 0x31464E41 || Fs != F || Hs < 1 || Cs != 2) { fprintf(stderr, "bad weights\n"); return 3; }
    long expect = 16 + 16L * F + 4L * (F * Hs + Hs + Hs * Cs + Cs);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    long off = 16;
    double mu[F], sd[F];
    for (int i = 0; i < F; i++) mu[i] = getd(w, off + 8L * i);
    off += 8L * F;
    for (int i = 0; i < F; i++) sd[i] = getd(w, off + 8L * i);
    off += 8L * F;
    const unsigned char *W1 = w + off; off += 4L * F * Hs;
    const unsigned char *b1 = w + off; off += 4L * Hs;
    const unsigned char *W2 = w + off; off += 4L * Hs * Cs;
    const unsigned char *b2 = w + off;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float hbuf[64], sbuf[8];
    double f[F];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        feats(xi, f);
        for (int u = 0; u < Hs; u++) {
            double a = getf(b1, 4L * u);
            for (int j = 0; j < F; j++)
                a += (float)((f[j] - mu[j]) / sd[j]) * getf(W1, 4L * ((long)j * Hs + u));
            hbuf[u] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < Cs; c++) {
            double s = getf(b2, 4L * c);
            for (int u = 0; u < Hs; u++) s += hbuf[u] * getf(W2, 4L * ((long)u * Cs + c));
            sbuf[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < Cs; c++) if (sbuf[c] > sbuf[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```