```hypothesis
Family: label-anofeat — a feature-based MLP for anomaly windows. Instead of learning to undo the sinusoid from raw bytes (which label-linear/MLP families must do from scratch), train.py removes a least-squares line per window and hands the network the detrended residual vector plus six scalar anomaly descriptors (slope, level shift between halves, max |second difference| for spikes, residual std / max / mean). The network then models residuals of smooth noisy sinusoids; spikes and level shifts become gross outliers in this representation. Expect a clear dev-accuracy gain over label-linear (the residualization is the hard part of this task, and it is done exactly, not learned from 4000 items). A result showing the family fails: dev accuracy at or below label-linear's, or a large train/dev gap (overfitting the feature pipeline) — then the residual features are not capturing the injected anomaly types.
Cost: ~70·32 + 64 multiply-adds per item — comparable to or below the table MLP families, and far below kNN/GBDT.
```
```python
"""label-anofeat: detrended-residual features + small ReLU MLP for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte window: least-squares line removed, residual vector (64) + scalars
[slope, mean, |half-mean diff|, max|2nd diff|, residual std, max|r|, mean|r|] (7) -> 71 features,
standardized, MLP H=32 ReLU, Adam, class-weighted cross-entropy (10% positives).
Format: int32 magic 0x414E4F46, nfeat, H, C; float32 mu[nfeat], sd[nfeat], W1[nfeat][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H, SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 32, 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, 64) uint8 -> float features
    x = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n, d = x.shape
    t = (np.arange(d, dtype=np.float64) / (d - 1.0)) - 0.5
    tc = t - t.mean()
    stt = (tc * tc).sum()
    xm = x.mean(axis=1, keepdims=True)
    slope = (x - xm) @ tc / stt                      # (n,)
    a = xm[:, 0] - slope * t.mean()
    r = x - (a[:, None] + slope[:, None] * t[None, :])
    half = d // 2
    halfdiff = np.abs(x[:, half:].mean(1) - x[:, :half].mean(1))
    d2 = np.abs(np.diff(x, n=2, axis=1)).max(1)
    rsd = r.std(1)
    rmax = np.abs(r).max(1)
    rmean = np.abs(r).mean(1)
    S = [slope, xm[:, 0], halfdiff, d2, rsd, rmax, rmean]
    return np.concatenate([r] + [s[:, None] for s in S], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n, k = F.shape
    mu = F.mean(0)
    sd = F.std(0); sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    # class weights for imbalance
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    w = (n / (C * np.maximum(cnt, 1.0))).astype(np.float32)[y]

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    tstep = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], w[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return P

            g = sg(h @ W2 + b2) * ww[:, None]
            g /= ww.sum()
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            tstep += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** tstep)) / (np.sqrt(v / (1 - 0.999 ** tstep)) + 1e-8)

    out = struct.pack("<4i", MAGIC, k, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat infer: ./infer weights.bin in.rec N
 * Header: int32 magic 0x414E4F46, nfeat, H, C; then float32 mu[nfeat], sd[nfeat],
 * W1[nfeat*H], b1[H], W2[H*C], b2[C]. Features computed here must match train.py:
 * x = byte*8/255 - 4; least-squares line over t=j/(d-1)-0.5 removed; features =
 * residual vector (d) + [slope, mean, |halfdiff|, max|2nd diff|, resid std, max|r|, mean|r|]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64
#define MAXF (MAXD + 7)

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights\n"); return 3; }
    int k = hd[1], H = hd[2], C = hd[3];
    if (k < 1 || k > MAXF || C < 1 || C > 256 || H < 1 ||
        nw != 16 + 4L * (2L * k + (long)k * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + k;
    const float *W1 = sd + k, *b1 = W1 + (long)k * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float F[MAXF], a[256], s[256];

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        int d = (int)len;
        if (d < 2 || d > MAXD) { fprintf(stderr, "item %ld bad length %u\n", i, len); return 3; }
        double tf[MAXD];
        for (int j = 0; j < d; j++) tf[j] = xi[j] * 8.0 / 255.0 - 4.0;
        double xm = 0; for (int j = 0; j < d; j++) xm += tf[j]; xm /= d;
        double tmean = (d - 1.0) / 2.0 / (d - 1.0) - 0.5; /* t = j/(d-1)-0.5, mean over j */
        (void)tmean; tmean = 0.0; /* mean of j/(d-1) is (d-1)/2/(d-1)=0.5, so mean t = 0 */
        double stt = 0, sxt = 0;
        for (int j = 0; j < d; j++) {
            double t = (double)j / (d - 1) - 0.5;
            stt += t * t; sxt += (tf[j] - xm) * t;
        }
        double slope = sxt / stt;
        double a0 = xm - slope * 0.0; /* t mean is 0 */
        double rsd = 0, rmax = 0, rmean = 0, halfdiff, d2max = 0;
        int half = d / 2;
        double s1 = 0, s2 = 0;
        for (int j = 0; j < d; j++) {
            double t = (double)j / (d - 1) - 0.5;
            double r = tf[j] - (a0 + slope * t);
            F[j] = (float)r;
            rsd += r * r;
            double ar = r < 0 ? -r : r;
            if (ar > rmax) rmax = ar;
            rmean += ar;
            if (j < half) s1 += tf[j]; else s2 += tf[j];
            if (j >= 2) {
                double dd = tf[j] - 2 * tf[j - 1] + tf[j - 2];
                if (dd < 0) dd = -dd;
                if (dd > d2max) d2max = dd;
            }
        }
        rsd = rsd / d;             /* population variance */
        rsd = rsd > 0 ? sqrt(rsd) : 0;
        rmean /= d;
        halfdiff = s2 / (d - half) - s1 / half;
        if (halfdiff < 0) halfdiff = -halfdiff;
        F[d + 0] = (float)slope; F[d + 1] = (float)xm; F[d + 2] = (float)halfdiff;
        F[d + 3] = (float)d2max; F[d + 4] = (float)rsd; F[d + 5] = (float)rmax;
        F[d + 6] = (float)rmean;
        int nf = d + 7;
        if (nf != k) { fprintf(stderr, "feature mismatch %d vs %d\n", nf, k); return 3; }

        double h[256];
        for (int u = 0; u < H; u++) {
            double acc = b1[u];
            for (int j = 0; j < k; j++)
                acc += (double)((F[j] - mu[j]) / sd[j]) * W1[(long)j * H + u];
            h[u] = acc > 0 ? acc : 0;
        }
        double bestv;
        int best = 0;
        for (int c = 0; c < C; c++) {
            double acc = b2[c];
            for (int u = 0; u < H; u++) acc += h[u] * W2[(long)u * C + c];
            s[c] = (float)acc;
            if (c == 0 || acc > bestv) { bestv = acc; best = c; }
        }
        (void)s;
        unsigned char out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```