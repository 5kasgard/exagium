```hypothesis
Family: label-anostat — a hand-crafted statistical-feature MLP. For each 64-sample window, infer.c computes 8 cheap deterministic features: sample sd, max |x-mean|/sd (spike), max |first diff|/sd, max |second diff|/sd, max over split points of |left mean − right mean|/sd (level shift), window mean, and zero-crossing counts of the two halves (frequency change). train.py standardizes these features on the training set and fits a small ReLU MLP (H=16) with Adam. The three anomaly types map directly onto these features, so a tiny model should separate them far better than 64 per-byte lookups, while inference costs only a few thousand simple float ops per item — cheaper than feat-mlp's 10k and comparable to label-linear's 2.4k instructions. If dev accuracy does not beat label-linear's 0.9595, the features are insufficient and the family fails.
```

```python
"""label-anostat: statistical-feature MLP for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, single thread, deterministic)
Features per window (float64): [sd, max|x-mean|/sd, max|d1|/sd, max|d2|/sd,
max split |meanL-meanR|/sd, mean, zero-crossings half1, zero-crossings half2].
Standardized by train mean/sd, then ReLU MLP (H=16), Adam, minibatch 64.
Weights: int32 magic 0x414E4F53, nf, H, C; float32 mu[nf], sd[nf],
W1[nf*H], b1[H], W2[H*C], b2[C]."""
import json, struct, sys

import numpy as np

SEED, H, LR, L2, EPOCHS, BATCH, MAGIC = 1, 16, 0.01, 1e-4, 300, 64, 0x414E4F53


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    n, d = X.shape
    mean = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd = np.where(sd == 0.0, 1.0, sd)
    f1 = np.abs(X - mean).max(axis=1) / sd[:, 0]
    d1 = np.abs(np.diff(X, axis=1)).max(axis=1) / sd[:, 0]
    d2 = np.abs(X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]).max(axis=1) / sd[:, 0]
    c = np.cumsum(X, axis=1)
    S = c[:, -1:]
    ts = np.arange(1, d, dtype=np.float64)
    left = c[:, :-1] / ts
    right = (S - c[:, :-1]) / (d - ts)
    f4 = np.abs(left - right).max(axis=1) / sd[:, 0]
    sg = np.sign(X - mean)
    ch = sg[:, 1:] != sg[:, :-1]
    f6 = ch[:, :31].sum(axis=1).astype(np.float64)
    f7 = ch[:, 31:].sum(axis=1).astype(np.float64)
    return np.stack([sd[:, 0], f1, d1, d2, f4, mean[:, 0], f6, f7], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    nf = F.shape[1]
    mu, fsd = F.mean(axis=0), F.std(axis=0)
    fsd = np.where(fsd == 0.0, 1.0, fsd)
    Z = ((F - mu) / fsd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (nf, H)) * np.sqrt(6.0 / nf)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * np.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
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
    out = struct.pack("<4i", MAGIC, nf, H, C)
    out += mu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anostat inference: ./infer weights.bin in.rec N
 * Features per 64-byte window must match train.py exactly; then a ReLU MLP. */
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

static double fsign(double v) { return v > 0 ? 1.0 : (v < 0 ? -1.0 : 0.0); }

/* features: 0 sd, 1 maxdev/sd, 2 max|d1|/sd, 3 max|d2|/sd, 4 max split mean gap/sd,
 * 5 mean, 6 zc half1, 7 zc half2 */
static void features(const unsigned char *x, int d, double *f) {
    double S = 0.0, S2 = 0.0;
    for (int i = 0; i < d; i++) { double v = (double)x[i]; S += v; S2 += v * v; }
    double mean = S / d;
    double var = S2 / d - mean * mean;
    double sd = var > 0 ? sqrt(var) : 1.0;
    double m1 = 0, m2 = 0, m3 = 0, ls = 0, leftS = 0;
    double prev1 = 0, prev2 = 0; int have1 = 0, have2 = 0;
    double zc1 = 0, zc2 = 0, psg = 0; int psg_valid = 0;
    for (int i = 0; i < d; i++) {
        double v = (double)x[i];
        double dev = fabs(v - mean);
        if (dev > m1) m1 = dev;
        leftS += v;
        double rightS = S - leftS;
        double gap = fabs((leftS / (i + 1)) - (rightS / (d - i - 1)));
        if (i < d - 1 && gap > ls) ls = gap;
        if (i < d - 1) {
            double d1v = v - (i ? (double)x[i - 1] : v);
            (void)d1v;
        }
        if (i >= 1) {
            double dd1 = (double)x[i] - (double)x[i - 1];
            if (have1 && fabs(dd1) > m2) m2 = fabs(dd1);
            prev1 = dd1; have1 = 1;
            if (i >= 2) {
                double dd2 = (double)x[i] - 2.0 * (double)x[i - 1] + (double)x[i - 2];
                if (have2 && fabs(dd2) > m3) m3 = fabs(dd2);
                prev2 = dd2; have2 = 1;
            }
        }
        double sg = fsign(v - mean);
        if (psg_valid && sg != psg) {
            if (i - 1 < 31) zc1 += 1.0; else zc2 += 1.0;
        }
        psg = sg; psg_valid = 1;
    }
    f[0] = sd; f[1] = m1 / sd; f[2] = m2 / sd; f[3] = m3 / sd;
    f[4] = ls / sd; f[5] = mean; f[6] = zc1; f[7] = zc2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *w = (float *)slurp(argv[1], &nw);
    if (nw < 16 || memcmp(w, "ANOS", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = ((int32_t *)w)[0];
    int nf = ((int32_t *)w)[1], H = ((int32_t *)w)[2], C = ((int32_t *)w)[3];
    if (magic != 0x414E4F53 || nf < 1 || nf > 64 || H < 1 || H > 256 || C < 1 || C > 256 ||
        nw != (16 + 4L * (2 * nf + (long)nf * H + H + (long)H * C + C))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = w + 4, *fsd = mu + nf, *W1 = fsd + nf, *b1 = W1 + (long)nf * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * nf);
    float *h = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, 64, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < nf; j++) a += ((f[j] - (double)mu[j]) / (double)fsd[j]) * (double)W1[(long)j * H + u];
            h[u] = a > 0 ? (float)a : 0.0f;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++)
            for (int c = 0; c < C; c++) s[c] += h[u] * W2[(long)u * C + c];
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```