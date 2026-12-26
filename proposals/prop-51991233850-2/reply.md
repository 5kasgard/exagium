```hypothesis
Family: label-featstat — a small MLP over 20 hand-engineered statistics of the 64-sample window
(mean, std, max deviation from mean, max second/first difference, split-half difference-energy contrast,
best-split mean shift (level shift), max CUSUM deviation, half stds, extrema and their positions,
tail fraction, skew, max z-scored first difference).
Rationale: the three injected anomaly types (spike, level shift, frequency change) are exactly what these
cheap statistics detect; a 32-unit ReLU head on standardized features should approach the 0.975-0.986 of
feat-mlp/anofeat while inference costs only a few thousand instructions (20 feature computations + two
tiny matmuls), far below the 8789-instruction anomfeat point and even the 2394 linear point.
Failure mode: if the quantized noise hides the shift/frequency signatures so the head can't beat
label-linear's 0.9595, or feature computation dominates cost without accuracy gain, the family fails.
```

```python
"""label-featstat: MLP over window statistics for byte time-series anomaly labels.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Weights: int32 magic 0x46414D32, F, H, C; float32 mu[F], sd[F], W1[F][H] (or [F][C] if H=0), b1[H], then
if H: float32 W2[H][C], b2[C]. Features computed identically in infer.c."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 400000, 200


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(np.frombuffer(data, np.uint8, k, i + 4))
        i += 4 + k
    return out


def features(x):
    # x: (n, d) float64 decoded bytes
    n, d = x.shape
    h = d // 2
    mean = x.mean(1)
    std = x.std(1)
    f = [mean, std, np.abs(x - mean[:, None]).max(1)]
    d1 = np.diff(x, axis=1)                      # (n, d-1)
    d2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    f.append(np.abs(d2).max(1))
    f.append(np.abs(d1).max(1))
    f.append(np.abs(d1).mean(1))
    f.append(np.abs(d1[:, :h]).mean(1))
    f.append(np.abs(d1[:, h:]).mean(1))
    cs = np.cumsum(x, axis=1)
    idx = np.arange(1, d, dtype=np.float64)
    lm = cs[:, :-1] / idx
    rm = (cs[:, -1:] - cs[:, :-1]) / (d - idx)
    f.append(np.abs(lm - rm).max(1))
    cc = np.cumsum(x - mean[:, None], axis=1)
    f.append(np.abs(cc).max(1))
    f.append(x[:, :h].std(1))
    f.append(x[:, h:].std(1))
    f.append(x.max(1))
    f.append(x.min(1))
    f.append(x.argmax(1) / (d - 1.0))
    f.append(x.argmin(1) / (d - 1.0))
    f.append((np.abs(x) > 3.5).mean(1))
    z = (x - mean[:, None]) / (std[:, None] + 1e-9)
    f.append((z ** 3).mean(1))
    md = d1.mean(1)
    sd = d1.std(1) + 1e-9
    f.append((np.abs(d1 - md[:, None]) / sd[:, None]).max(1))
    return np.stack(f, axis=1)                   # (n, F)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    Fv = features(X)
    mu = Fv.mean(0)
    sd = Fv.std(0)
    sd[sd == 0.0] = 1.0
    Z = ((Fv - mu) / sd).astype(np.float32)
    n, F = Z.shape
    rng = np.random.default_rng(SEED)
    if H:
        W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((F, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zb, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            if H:
                a = zb @ W1 + b1
                hact = np.maximum(a, 0)
                g = sg(hact @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [zb.T @ gh + L2 * W1, gh.sum(0), hact.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(zb @ W1 + b1)
                grads = [zb.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46414D32, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featstat infer: ./infer weights.bin in.rec N
 * Features computed exactly as in train.py (see there for the weight format). Output: one byte per item. */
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
#define MAXF 64

static double xf[MAXD], d1[MAXD], d2[MAXD], fbuf[MAXF];

static void compute_features(const unsigned char *b, int d) {
    int h = d / 2, i;
    double mean = 0.0, m2 = 0.0, sumd1 = 0.0, sumd1a = 0.0, sumd1a1 = 0.0, sumd1a2 = 0.0;
    for (i = 0; i < d; i++) xf[i] = (double)b[i] * (8.0 / 255.0) - 4.0;
    for (i = 0; i < d; i++) mean += xf[i];
    mean /= d;
    for (i = 0; i < d; i++) { double v = xf[i] - mean; m2 += v * v; }
    double std = sqrt(m2 / d);
    double maxdev = 0.0, maxd1 = 0.0, maxd2 = 0.0, mn = xf[0], mx = xf[0];
    int amx = 0, amn = 0;
    long tail = 0;
    double csum = 0.0, maxcc = 0.0, maxsplit = 0.0, runtot = 0.0;
    for (i = 0; i < d; i++) {
        if (xf[i] > mx) { mx = xf[i]; amx = i; }
        if (xf[i] < mn) { mn = xf[i]; amn = i; }
        if (fabs(xf[i]) > 3.5) tail++;
        csum += xf[i] - mean;
        runtot += xf[i];
        if (fabs(csum) > maxcc) maxcc = fabs(csum);
    }
    for (i = 0; i < d - 1; i++) {
        d1[i] = xf[i + 1] - xf[i];
        sumd1 += d1[i];
        if (fabs(d1[i]) > maxd1) maxd1 = fabs(d1[i]);
    }
    for (i = 0; i < d - 2; i++) {
        d2[i] = xf[i + 2] - 2 * xf[i + 1] + xf[i];
        if (fabs(d2[i]) > maxd2) maxd2 = fabs(d2[i]);
    }
    for (i = 0; i < d - 1; i++) {
        sumd1a += fabs(d1[i]);
        if (i < h) sumd1a1 += fabs(d1[i]); else sumd1a2 += fabs(d1[i]);
    }
    /* best-split mean difference */
    double tot = runtot;
    for (i = 1; i < d; i++) {
        double left = 0.0, right = 0.0;
        int j;
        left = 0.0;
        for (j = 0; j < i; j++) left += xf[j];
        right = tot - left;
        double diff = fabs(left / i - right / (d - i));
        if (diff > maxsplit) maxsplit = diff;
    }
    /* stats of d1 */
    double md = sumd1 / (d - 1), v2 = 0.0, m3 = 0.0, maxzd1 = 0.0;
    for (i = 0; i < d - 1; i++) { double v = d1[i] - md; v2 += v * v; }
    double sd1 = sqrt(v2 / (d - 1)) + 1e-9;
    for (i = 0; i < d - 1; i++) {
        double z = fabs((d1[i] - md) / sd1);
        if (z > maxzd1) maxzd1 = z;
    }
    for (i = 0; i < d; i++) { double z = (xf[i] - mean) / (std + 1e-9); m3 += z * z * z; }
    double std1 = 0.0, std2 = 0.0;
    { double s = 0.0, s2 = 0.0;
      for (i = 0; i < h; i++) { s += xf[i]; s2 += xf[i] * xf[i]; }
      std1 = sqrt(s2 / h - (s / h) * (s / h));
      s = 0.0; s2 = 0.0;
      for (i = h; i < d; i++) { s += xf[i]; s2 += xf[i] * xf[i]; }
      std2 = sqrt(s2 / (d - h) - (s / (d - h)) * (s / (d - h))); }
    int k = 0;
    fbuf[k++] = mean;
    fbuf[k++] = std;
    fbuf[k++] = maxdev = 0.0;
    { double mv = 0.0; for (i = 0; i < d; i++) { double v = fabs(xf[i] - mean); if (v > mv) mv = v; } fbuf[k - 1] = mv; }
    fbuf[k++] = maxd2;
    fbuf[k++] = maxd1;
    fbuf[k++] = sumd1a / (d - 1);
    fbuf[k++] = sumd1a1 / h;
    fbuf[k++] = sumd1a2 / (double)(d - 1 - h);
    fbuf[k++] = maxsplit;
    fbuf[k++] = maxcc;
    fbuf[k++] = std1;
    fbuf[k++] = std2;
    fbuf[k++] = mx;
    fbuf[k++] = mn;
    fbuf[k++] = (double)amx / (d - 1.0);
    fbuf[k++] = (double)amn / (d - 1.0);
    fbuf[k++] = (double)tail / d;
    fbuf[k++] = m3 / d;
    fbuf[k++] = maxzd1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46414D32) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (F < 1 || F > MAXF || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * W;
    const float *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    double *z = malloc(sizeof(double) * F);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        compute_features(xi, 64);
        for (int f = 0; f < F; f++) z[f] = (fbuf[f] - (double)mu[f]) / ((double)sd[f] == 0.0 ? 1.0 : (double)sd[f]);
        for (int w = 0; w < W; w++) {
            double a = b1[w];
            for (int f = 0; f < F; f++) a += z[f] * W1[(long)f * W + w];
            acc[w] = (float)(H ? (a > 0.0 ? a : 0.0) : a);
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float hact = acc[u];
                if (hact > 0.0f) for (int c = 0; c < C; c++) s[c] += hact * W2[(long)u * C + c];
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