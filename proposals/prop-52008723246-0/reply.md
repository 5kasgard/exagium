```hypothesis
Family: label-anofeat-mlp — a small MLP over hand-crafted anomaly features of the 64-byte window.
Features: z-scored samples, first/second differences (scaled by window sd), residuals from a
rolling median-of-5 (catches injected spikes), first-half vs second-half mean shift (catches
level shifts), max |diff| / std of diffs / max |residual| (catches frequency changes). These
directly match the three anomaly types in the card, so a tiny ReLU layer (H=16) on ~258
features should beat the raw-byte linear table (0.9595) and approach anomfeat (0.975) at a
fraction of its cost (~2-3k instructions/item: feature pass is O(d) with small constants plus
258*16 MACs). Failure signature: if dev accuracy <= ~0.96, the features do not separate the
anomaly types better than raw bytes and the family should be dropped.
```

```python
"""label-anofeat-mlp: hand-crafted anomaly features + small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features per 64-byte window (all double, computed identically in infer.c):
  z-scored samples (64), diff1/sd (63), diff2/sd (62), (v - rolling median of 5)/sd (64),
  (mean last32 - mean first32)/sd, max|resid|, std(diff1), max|diff1|  -> nf = 258.
Weights: int32 magic 0x41464B31, nf, H, C; float32 mu[nf], sd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H, SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 16, 1, 3e-3, 1e-4, 64, 600000, 150
MAGIC = 0x41464B31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n, d = V.shape
    mu = V.mean(axis=1, keepdims=True)
    sd = V.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    z = (V - mu) / sd
    d1 = np.diff(V, axis=1) / sd
    d2 = np.diff(V, 2, axis=1) / sd
    idx = np.arange(d)[:, None] + np.array([-2, -1, 0, 1, 2])[None, :]
    idx = np.clip(idx, 0, d - 1)
    med = np.median(V[:, idx], axis=2)  # median of 5 = 3rd of sorted
    res = (V - med) / sd
    m1 = V[:, :d // 2].mean(axis=1)
    m2 = V[:, d // 2:].mean(axis=1)
    shift = (m2 - m1) / sd[:, 0]
    maxres = np.abs(res).max(axis=1)
    sdd1 = d1.std(axis=1)
    maxd1 = np.abs(d1).max(axis=1)
    return np.concatenate([z, d1, d2, res, shift[:, None], maxres[:, None],
                           sdd1[:, None], maxd1[:, None]], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = features(V)
    nf = F.shape[1]
    fmu, fsd = F.mean(0), F.std(0)
    fsd = np.where(fsd < 1e-6, 1.0, fsd)
    Z = ((F - fmu) / fsd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (nf, H)) * math.sqrt(6.0 / nf)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    wpos = (n - (y == 1).sum()) / max((y == 1).sum(), 1)
    cw = np.where(y == 1, wpos, 1.0)
    cwsum = cw.sum()
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zb, yy, w = Z[idx], y[idx], cw[idx]
            ws = w.sum()
            a = zb @ W1 + b1
            hmask = a > 0
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P * w[:, None] / ws).astype(np.float32)
            gh = ((g @ W2.T) * hmask).astype(np.float32)
            grads = [zb.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, nf, H, C)
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat-mlp: ./infer weights.bin in.rec N
 * Recomputes the same features as train.py on each 64-byte window, then a ReLU MLP.
 * Weights: int32 magic 0x41464B31, nf, H, C; f32 mu[nf], sd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 258
#define HMAX 64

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median5(const double *v, int i, int d) {
    double w[5];
    int off[5] = {-2, -1, 0, 1, 2};
    for (int t = 0; t < 5; t++) {
        int j = i + off[t];
        if (j < 0) j = 0;
        if (j > d - 1) j = d - 1;
        w[t] = v[j];
    }
    qsort(w, 5, sizeof(double), cmpd);
    return w[2];
}

static void compute_features(const unsigned char *b, double *f) {
    double v[D], mu = 0, m2 = 0, sd;
    for (int i = 0; i < D; i++) v[i] = b[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < D; i++) mu += v[i];
    mu /= D;
    for (int i = 0; i < D; i++) { double e = v[i] - mu; m2 += e * e; }
    sd = m2 / D;
    sd = sd < 1e-12 ? 1.0 : (sd > 0 ? sqrt(sd) : 1.0);
    if (sd < 1e-6) sd = 1.0;
    int o = 0;
    for (int i = 0; i < D; i++) f[o++] = (v[i] - mu) / sd;                 /* z      */
    for (int i = 0; i < D - 1; i++) f[o++] = (v[i + 1] - v[i]) / sd;       /* diff1  */
    for (int i = 0; i < D - 2; i++) f[o++] = (v[i + 2] - 2 * v[i + 1] + v[i]) / sd; /* diff2 */
    double maxres = 0;
    for (int i = 0; i < D; i++) {
        double r = (v[i] - median5(v, i, D)) / sd;
        f[o++] = r;
        double ar = r < 0 ? -r : r;
        if (ar > maxres) maxres = ar;
    }
    double m1 = 0, m2h = 0;
    for (int i = 0; i < D / 2; i++) m1 += v[i];
    for (int i = D / 2; i < D; i++) m2h += v[i];
    m1 /= D / 2; m2h /= D - D / 2;
    f[o++] = (m2h - m1) / sd;
    f[o++] = maxres;
    double ds = 0, dm = 0, maxd1 = 0;
    for (int i = 0; i < D - 1; i++) { double e = v[i + 1] - v[i]; ds += e; dm += e * e;
        double ae = e < 0 ? -e : e; if (ae > maxd1) maxd1 = ae; }
    ds /= D - 1; dm = dm / (D - 1) - ds * ds;
    f[o++] = dm > 0 ? sqrt(dm) : 0.0;
    f[o++] = maxd1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41464B31) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || H < 1 || H > HMAX || nf != NF ||
        nw != 16 + 4L * (2L * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sdw = mu + nf;
    const float *W1 = sdw + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    static double f[NF];
    float hbuf[HMAX], s[256];
    unsigned char out1, label[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        compute_features(xi, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < nf; j++) {
                double fj = f[j];
                fj = (fj - (double)mu[j]) / ((double)sdw[j] < 1e-6 ? 1.0 : (double)sdw[j]);
                a += (double)W1[(long)j * H + u] * fj;
            }
            hbuf[u] = (float)(a > 0.0 ? a : 0.0);
        }
        for (int c = 0; c < C; c++) {
            double a = b2[c];
            for (int u = 0; u < H; u++) a += (double)W2[(long)u * C + c] * hbuf[u];
            s[c] = (float)a;
        }
        out1 = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[out1]) out1 = (unsigned char)c;
        label[0] = out1;
        put_rec(stdout, label, 1);
    }
    return 0;
}
```