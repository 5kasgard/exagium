```hypothesis
Family: label-spikefeat — handcrafted time-series anomaly features (median-filter residuals, jump/curvature stats, half-window contrasts, CUSUM, sign-change asymmetry) feeding a small standardized ReLU MLP trained with Adam.
Rationale: the three injected anomaly types (spike, level shift, frequency change) are each directly captured by a specific feature (max residual / half-mean gap and CUSUM / second-difference energy contrast), so a few dozen informative features should beat 64 raw z-scored byte tables of label-linear, which must learn the temporal structure from scratch. All features are computed identically (double precision) in train.py and infer.c, so inference is a fixed 16-feature MLP pass — also much cheaper per item than 64 table lookups plus a large linear layer if H is small.
Falsification: if dev accuracy of this family is not above label-linear's (or not equal at lower ns/item), the engineered features are missing the anomaly modes and the family fails.
```
```python
"""label-spikefeat: engineered anomaly features + small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (per 64-sample window, v = x*8/255 - 4): median-filter-5 residual stats (max/mean/std/skew/top-gap,
half contrasts), |v| max, first/second difference stats, half-window mean gap, residual-std ratio,
second-difference half-energy gap, CUSUM max, sign-change asymmetry. Standardized, Adam, H hidden units.
Weights: int32 magic 0x31465053, nf, H, C; float32 mu[nf] sd[nf] W1[nf*H] b1[H] W2[H*C] b2[C]."""
import json, math, struct, sys

import numpy as np

H = 24
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x31465053


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    pad = np.concatenate([v[:, 2:0:-1], v, v[:, -1:-3:-1]], axis=1)
    M = np.median(np.stack([pad[:, i:i + 64] for i in range(5)]), axis=0)
    R = v - M
    aR = np.abs(R)
    d1 = np.diff(v, axis=1)
    a1 = np.abs(d1)
    d2 = v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]
    a2 = np.abs(d2)
    h1, h2 = v[:, :32].mean(1), v[:, 32:].mean(1)
    s1, s2 = R[:, :32].std(1) + 1e-9, R[:, 32:].std(1) + 1e-9
    e1 = np.sqrt((d2[:, :31] ** 2).mean(1))
    e2 = np.sqrt((d2[:, 31:] ** 2).mean(1))
    cs = np.cumsum(v - v.mean(1, keepdims=True), axis=1)
    sg = np.sign(d1)
    sc = (sg[:, 1:] != sg[:, :-1]).astype(np.float64)
    part = np.sort(aR, axis=1)
    return np.stack([
        aR.max(1), aR.mean(1), R.std(1), a1.max(1), a1.mean(1), a2.max(1),
        np.sqrt((d2 ** 2).mean(1)), np.abs(h1 - h2), np.log(s2 / s1),
        np.abs(e1 - e2), np.abs(cs).max(1) / 64.0,
        (sc[:, :31].sum(1) - sc[:, 31:].sum(1)) / 32.0,
        np.abs(v).max(1), R.mean(1), part[:, -1] - part[:, -2],
        np.abs(aR[:, :32].max(1) - aR[:, 32:].max(1)),
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (nf, H)) * math.sqrt(6.0 / nf)).astype(np.float32)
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
                m, vv = state[i]
                m *= 0.9; m += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-spikefeat inference: ./infer weights.bin in.rec N
 * Features must match train.py exactly (double precision). Output: one byte per record, argmax class. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 16
#define MAGIC 0x31465053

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
    return x < y ? -1 : x > y ? 1 : 0;
}

static double med5(double *a) { qsort(a, 5, sizeof(double), cmpd); return a[2]; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf = hd[1], H = hd[2], C = hd[3];
    if (nf != NF || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2 * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[64], win[5], F[NF];
    float h[H > 0 ? H : 1], s[C > 0 ? C : 1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) v[j] = xi[j] * (8.0 / 255.0) - 4.0;
        double R[64], aR[64], d1[63], d2[62];
        for (int j = 0; j < 64; j++) {
            for (int t = 0; t < 5; t++) {
                int idx = j + t - 2;
                if (idx < 0) idx = -idx; else if (idx > 63) idx = 126 - idx;
                win[t] = v[idx];
            }
            R[j] = v[j] - med5(win);
            aR[j] = R[j] > 0 ? R[j] : -R[j];
        }
        for (int j = 0; j < 63; j++) d1[j] = v[j + 1] - v[j];
        for (int j = 0; j < 62; j++) d2[j] = v[j + 2] - 2.0 * v[j + 1] + v[j];
        double maxaR = 0, meanaR = 0, meanR = 0, maxa1 = 0, meana1 = 0, maxa2 = 0;
        for (int j = 0; j < 64; j++) { if (aR[j] > maxaR) maxaR = aR[j]; meanaR += aR[j]; meanR += R[j]; }
        meanaR /= 64.0; meanR /= 64.0;
        for (int j = 0; j < 63; j++) { double a = d1[j] > 0 ? d1[j] : -d1[j]; if (a > maxa1) maxa1 = a; meana1 += a; }
        meana1 /= 63.0;
        for (int j = 0; j < 62; j++) { double a = d2[j] > 0 ? d2[j] : -d2[j]; if (a > maxa2) maxa2 = a; }
        double mR = meanR, sr2 = 0;
        for (int j = 0; j < 64; j++) sr2 += (R[j] - mR) * (R[j] - mR);
        double sR = sqrt(sr2 / 64.0);
        double sd2 = 0;
        for (int j = 0; j < 62; j++) sd2 += d2[j] * d2[j];
        double rms2 = sqrt(sd2 / 62.0);
        double mh1 = 0, mh2 = 0, sh1 = 0, sh2 = 0, e1 = 0, e2 = 0;
        for (int j = 0; j < 32; j++) { mh1 += v[j]; sh1 += R[j] * R[j]; e1 += d2[j] * d2[j]; }
        for (int j = 32; j < 64; j++) { mh2 += v[j]; sh2 += R[j] * R[j]; }
        for (int j = 31; j < 62; j++) e2 += d2[j] * d2[j];
        mh1 /= 32.0; mh2 /= 32.0;
        sh1 = sqrt(sh1 / 32.0) + 1e-9; sh2 = sqrt(sh2 / 32.0) + 1e-9;
        e1 = sqrt(e1 / 31.0); e2 = sqrt(e2 / 31.0);
        double vm = 0, maxv = 0, maxcs = 0, cs = 0;
        for (int j = 0; j < 64; j++) vm += v[j];
        vm /= 64.0;
        for (int j = 0; j < 64; j++) { cs += v[j] - vm; double a = cs > 0 ? cs : -cs; if (a > maxcs) maxcs = a;
            double av = v[j] > 0 ? v[j] : -v[j]; if (av > maxv) maxv = av; }
        int sc1 = 0, sc2 = 0;
        for (int j = 0; j < 62; j++) {
            int ch = ((d1[j] > 0) - (d1[j] < 0)) != ((d1[j + 1] > 0) - (d1[j + 1] < 0));
            if (j < 31) sc1 += ch; else sc2 += ch;
        }
        double top1 = 0, top2 = 0, hr1 = 0, hr2 = 0;
        for (int j = 0; j < 64; j++) {
            if (aR[j] > top1) { top2 = top1; top1 = aR[j]; } else if (aR[j] > top2) top2 = aR[j];
            if (j < 32) { if (aR[j] > hr1) hr1 = aR[j]; } else { if (aR[j] > hr2) hr2 = aR[j]; }
        }
        F[0] = maxaR; F[1] = meanaR; F[2] = sR; F[3] = maxa1; F[4] = meana1; F[5] = maxa2;
        F[6] = rms2; F[7] = mh1 - mh2 > 0 ? mh1 - mh2 : mh2 - mh1; F[8] = log(sh2 / sh1);
        F[9] = e1 - e2 > 0 ? e1 - e2 : e2 - e1; F[10] = maxcs / 64.0;
        F[11] = (double)(sc1 - sc2) / 32.0; F[12] = maxv; F[13] = meanR;
        F[14] = top1 - top2; F[15] = hr1 - hr2 > 0 ? hr1 - hr2 : hr2 - hr1;
        float z[NF];
        for (int j = 0; j < NF; j++) z[j] = (float)((F[j] - mu[j]) / sd[j]);
        for (int u = 0; u < H; u++) {
            float a = b1[u];
            for (int j = 0; j < NF; j++) a += z[j] * W1[(long)j * H + u];
            h[u] = a > 0.0f ? a : 0.0f;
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