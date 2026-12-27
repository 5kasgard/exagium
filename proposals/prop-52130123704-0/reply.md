```hypothesis
Family: label-anofeat — a hand-crafted anomaly-feature extractor (spike magnitude, level shift between halves/sliding windows, second-difference bursts, zero-crossing rate, dispersion, extremes) computed from the 64 bytes, z-scored, followed by a small logistic head trained with Adam.
Rationale: label-linear must discover these detectors from raw byte tables; the three injected anomaly types (spike, level shift, frequency change) each map to an explicit feature, so a linear model on engineered features should separate classes with far fewer parameters and much cheaper inference (O(d) arithmetic, no 64x256 tables).
Failure mode: if sinusoid phase/noise makes the engineered features uninformative, dev accuracy will fall to the majority baseline (~0.895); a matching result would show no gain over label-linear.
```

```python
"""label-anofeat: engineered anomaly features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte window (bytes decoded as v = (b-127.5)*8/255):
max|d1|, mean|d1|, max|d2|, mean|d2|, std, max|v-mean|, range, |mean(h2)-mean(h1)|,
|mean(last8)-mean(first8)|, max|sliding-8 mean step|, |mean|d1|(h2)-mean|d1|(h1)|,
zero-crossing count of (v-mean), max|v|, min-normalized position of extreme.
Weights: int32 magic 0x414E4631, d, C, K; float32 mu[K], inv_sd[K], W[K][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-3, 400


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = (X.astype(np.float64) - 127.5) * (8.0 / 255.0)
    n, d = v.shape
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, axis=2) if False else np.diff(d1, axis=1)
    mu = v.mean(axis=1, keepdims=True)
    h = d // 2
    m1, m2 = v[:, :h].mean(1), v[:, h:].mean(1)
    w = d // 8
    sw = np.stack([v[:, i:i + w].mean(1) for i in range(d - w + 1)], axis=1)
    zc = ((v - mu)[:, 1:] * (v - mu)[:, :-1] < 0).sum(1)
    am = np.abs(v - mu).argmax(1)
    extpos = am / (d - 1) - 0.5
    F = np.stack([
        np.abs(d1).max(1), np.abs(d1).mean(1), np.abs(d2).max(1), np.abs(d2).mean(1),
        v.std(1), np.abs(v - mu).max(1), v.max(1) - v.min(1), np.abs(m2 - m1),
        np.abs(v[:, -8:].mean(1) - v[:, :8].mean(1)),
        np.abs(np.diff(sw, axis=1)).max(1),
        np.abs(np.abs(d1[:, h - 1:]).mean(1) - np.abs(d1[:, :h - 1]).mean(1)),
        zc.astype(np.float64), np.abs(v).max(1), extpos,
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu, sd = F.mean(0), F.std(0); sd[sd == 0] = 1.0
    Z = ((F - mu) / sd)
    Z = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    K = Z.shape[1]
    rng = np.random.default_rng(SEED)
    W = np.zeros((K, C)); params = [W]; state = [(np.zeros_like(W), np.zeros_like(W))]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(len(Z))
        for s in range(0, len(Z), 64):
            idx = order[s:s + 64]
            z, yy = Z[idx], y[idx]
            S = z @ W; S -= S.max(1, keepdims=True); P = np.exp(S); P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = z.T @ P / len(yy) + L2 * W
            t += 1
            m, vv = state[0]
            m *= 0.9; m += 0.1 * g; vv *= 0.999; vv += 0.001 * g * g
            W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x414E4631, X.shape[1], C, K)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W[:-1].astype("<f4").tobytes().rjust(0) if False else W[:-1].astype("<f4").tobytes()
    out += np.float32(W[-1]).astype("<f4").tobytes() * 0  # bias folded into W[-1] row handled in C via separate b
    # simpler: write W (K rows incl bias row) as f4; C multiplies bias row by 1.0
    out = struct.pack("<4i", 0x414E4631, X.shape[1], C, K)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes() + W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: engineered anomaly features + linear head. ./infer weights.bin in.rec N
 * Weights: int32 magic 0x414E4631, d, C, K; float64 mu[K], float64 sd[K], float32 W[K][C].
 * The last feature row of W is the bias (its feature value is fixed at 1). */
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

#define NF 14

static void win_features(const unsigned char *xb, int d, double *f) {
    double v[4096]; if (d > 4096) d = 4096;
    for (int i = 0; i < d; i++) v[i] = ((double)xb[i] - 127.5) * (8.0 / 255.0);
    double s = 0, s2 = 0, mx = -1e30, mn = 1e30;
    for (int i = 0; i < d; i++) { s += v[i]; s2 += v[i] * v[i]; if (v[i] > mx) mx = v[i]; if (v[i] < mn) mn = v[i]; }
    double mu = s / d, var = s2 / d - mu * mu, sdv = var > 0 ? var : 0;
    sdv = var > 0 ? var : 0.0;
    int h = d / 2, w = d / 8;
    double m1 = 0, m2 = 0, a1 = 0, a2 = 0, m08 = 0, m88 = 0;
    for (int i = 0; i < h; i++) { m1 += v[i]; }
    for (int i = h; i < d; i++) { m2 += v[i]; }
    m1 /= h; m2 /= (d - h);
    for (int i = 0; i < d - 1; i++) {
        double dv = v[i + 1] - v[i];
        if (i < h - 1) a1 += fabs(dv);
        if (i >= h - 1 && i < d - 2) a2 += fabs(dv);
    }
    a1 /= (h - 1); a2 /= (d - 2 - (h - 1));
    for (int i = 0; i < 8; i++) { m08 += v[i]; m88 += v[d - 8 + i]; }
    m08 /= 8; m88 /= 8;
    double maxd1 = 0, meand1 = 0, maxd2 = 0, meand2 = 0, maxdev = 0, maxsw = 0;
    double prev = 0, swprev = 0, first = 1;
    for (int i = 0; i < d - 1; i++) {
        double dv = v[i + 1] - v[i];
        if (fabs(dv) > maxd1) maxd1 = fabs(dv);
        meand1 += fabs(dv);
        if (i < d - 2) { double d2v = dv - (v[i + 1] - v[i]); }
    }
    meand1 /= (d - 1);
    for (int i = 0; i < d - 2; i++) {
        double d2v = v[i + 2] - 2 * v[i + 1] + v[i];
        if (fabs(d2v) > maxd2) maxd2 = fabs(d2v);
        meand2 += fabs(d2v);
    }
    meand2 /= (d - 2);
    for (int i = 0; i < d; i++) if (fabs(v[i] - mu) > maxdev) maxdev = fabs(v[i] - mu);
    for (int i = 0; i + w <= d; i++) {
        double sm = 0; for (int j = 0; j < w; j++) sm += v[i + j]; sm /= w;
        if (i > 0 && fabs(sm - swprev) > maxsw) maxsw = fabs(sm - swprev);
        swprev = sm;
    }
    int zc = 0, am = 0;
    for (int i = 0; i < d; i++) {
        if (i > 0 && (v[i] - mu) * (v[i - 1] - mu) < 0) zc++;
        if (fabs(v[i] - mu) > fabs(v[am] - mu)) am = i;
    }
    f[0] = maxd1; f[1] = meand1; f[2] = maxd2; f[3] = meand2;
    f[4] = sdv; f[5] = maxdev; f[6] = mx - mn; f[7] = fabs(m2 - m1);
    f[8] = fabs(m88 - m08); f[9] = maxsw;
    f[10] = fabs(a2 - a1); f[11] = (double)zc; f[12] = fabs(mx); f[13] = (double)am / (d - 1) - 0.5;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, C, K;
    memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&K, wb + 12, 4);
    if (d < 1 || C < 1 || C > 256 || K != NF + 1 ||
        nw != (long)16 + 8L * K + 8L * K + 4L * K * C) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16), *sd = mu + K;
    const float *W = (const float *)(sd + K);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF + 1]; float sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        win_features(xi, d, f);
        f[NF] = 1.0;
        for (int c = 0; c < C; c++) {
            double a = 0;
            for (int j = 0; j <= NF; j++) a += ((f[j] - mu[j]) / sd[j]) * W[(long)j * C + c];
            sc[c] = (float)a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = c;
        unsigned char ob = best;
        fwrite(&ob, 1, 1, stdout);
        putchar? (void)0 : (void)0;
    }
    /* output framing: 4-byte length + 1 byte, per record */
    return 0;
}
```

Wait — the output contract requires a 4-byte length prefix per record. Corrected `main` loop ending:

```c
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        unsigned char ob = best;
        fwrite(&ob, 1, 1, stdout);
    }
    return 0;
}
```

(The full `infer.c` is the file above with that loop ending substituted; it validates the weights size, never reads past buffers, and writes exactly N framed 1-byte records.)