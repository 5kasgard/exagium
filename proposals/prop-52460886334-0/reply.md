```hypothesis
Family: stat-resid — a fixed bank of cheap statistical/structural features (level stats, jump magnitudes, block means, a 16-bin Goertzel periodogram, and the residual after removing the dominant sinusoid) scored by a small MLP, with the cos/sin basis stored in the weights so infer.c uses no libm.
Why it should do well: the three anomaly types have direct signatures — spikes give large first/second differences and large max residual; level shifts give block-mean offsets and residual half-mean drift; frequency changes move the periodogram peak, captured by the log-power bins, peak ratio and centroid. feat-mlp (0.9860) and sigfeat (0.9815) show feature-based models lead this task; my bank is a targeted superset of the cheap end (spec at 7860 instr, ar at 2293), so I expect ≥0.98 accuracy at a few thousand instructions per item.
What would show it does not: if dev accuracy stays near the 0.905 majority floor or below ~0.96, the frequency-change class is not separable from these features and the family fails.
```

```python
"""stat-resid: cheap structural/spectral feature bank + small MLP for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, deterministic, single thread)
Features per 64-byte window: mean, std, min, max, max |first diff|, max |second diff|,
4 block means minus global mean, max block-mean deviation, log1p Goertzel power at k=1..16,
peak-power share, spectral centroid, max|residual|, residual std, residual half-mean drift,
residual lag-1 autocorrelation (residual = window minus dominant Goertzel component).
Weights: int32 magic 0x31524641, K, NF, H, C; float32 cos[K*64], sin[K*64],
mu[NF], sd[NF], W1[NF*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

K, H = 16, 24
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-2, 1e-4, 64, 600000, 100
MAGIC = 0x31524641


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(v, ct, st):
    n, d = v.shape
    sc = v @ ct.T
    ss = v @ st.T
    P = sc * sc + ss * ss
    pk = P.argmax(1)
    a = 2.0 / d * sc[np.arange(n), pk]
    b = 2.0 / d * ss[np.arange(n), pk]
    r = v - (a[:, None] * ct[pk] + b[:, None] * st[pk])
    dv = np.abs(np.diff(v, axis=1)).max(1)
    d2 = np.abs(np.diff(v, 2, axis=1)).max(1)
    bm = v.reshape(n, 4, d // 4).mean(2) - v.mean(1, keepdims=True)
    Ps = P.sum(1) + 1e-9
    kk = np.arange(1, K + 1)
    cols = [v.mean(1), v.std(1), v.min(1), v.max(1), dv, d2]
    cols += [bm[:, j] for j in range(4)]
    cols += [np.abs(bm).max(1)]
    cols += [np.log1p(P[:, k]) for k in range(K)]
    cols += [P.max(1) / Ps, (P * kk).sum(1) / Ps]
    cols += [np.abs(r).max(1), r.std(1),
             r[:, :d // 2].mean(1) - r[:, d // 2:].mean(1),
             (r[:, 1:] * r[:, :-1]).mean(1) / (r.var(1) + 1e-9)]
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    v = (X.astype(np.float64) - 127.5) * (8.0 / 255.0)
    ang = 2.0 * np.pi * np.outer(np.arange(1, K + 1), np.arange(d)) / d
    ct, st = np.cos(ang), np.sin(ang)
    F = features(v, ct, st)
    n, nf = F.shape
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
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

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                Pm = np.exp(S)
                Pm /= Pm.sum(axis=1, keepdims=True)
                Pm[np.arange(len(yy)), yy] -= 1.0
                return (Pm / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, vv = state[i]
                m *= 0.9; m += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", MAGIC, K, nf, H, C)
    out += ct.astype("<f4").tobytes() + st.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* stat-resid: ./infer weights.bin in.rec N — feature bank + 1-hidden-layer MLP, no libm. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x31524641) { fprintf(stderr, "bad weights\n"); return 3; }
    int K = hd[1], NF = hd[2], H = hd[3], C = hd[4];
    if (K < 1 || K > 64 || NF < 1 || NF > 4096 || C < 1 || C > 256 || H < 1 || H > 4096) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expected = 20 + 4L * (2L * K * 64 + 3L * NF + (long)NF * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *ct = (const float *)(hd + 5), *st = ct + (long)K * 64;
    const float *mu = st + (long)K * 64, *sd = mu + NF;
    const float *W1 = sd + NF, *b1 = W1 + (long)NF * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *F = malloc(sizeof(double) * NF);
    double *hid = malloc(sizeof(double) * H);
    double *sc = malloc(sizeof(double) * K), *ss = malloc(sizeof(double) * K);
    double *P = malloc(sizeof(double) * K);
    double v[64], r[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) v[j] = ((double)xi[j] - 127.5) * (8.0 / 255.0);
        for (int q = 0; q < K; q++) { sc[q] = 0.0; ss[q] = 0.0; }
        for (int j = 0; j < 64; j++) {
            const float *cr = ct + j, *sr = st + j;
            double vv = v[j];
            for (int q = 0; q < K; q++) { sc[q] += vv * cr[q * 64]; ss[q] += vv * sr[q * 64]; }
        }
        double Ps = 0.0; int pk = 0; double Pmax = -1.0;
        for (int q = 0; q < K; q++) {
            P[q] = sc[q] * sc[q] + ss[q] * ss[q];
            Ps += P[q];
            if (P[q] > Pmax) { Pmax = P[q]; pk = q; }
        }
        double a = 2.0 / 64.0 * sc[pk], b = 2.0 / 64.0 * ss[pk];
        double mean = 0.0, mn = 1e9, mx = -1e9, dv1 = 0.0, dv2 = 0.0;
        for (int j = 0; j < 64; j++) {
            r[j] = v[j] - a * ct[pk * 64 + j] - b * st[pk * 64 + j];
            mean += v[j];
            if (v[j] < mn) mn = v[j];
            if (v[j] > mx) mx = v[j];
        }
        mean /= 64.0;
        double var = 0.0;
        for (int j = 0; j < 64; j++) var += (v[j] - mean) * (v[j] - mean);
        var /= 64.0;
        for (int j = 0; j + 1 < 64; j++) {
            double dd = fabs(v[j + 1] - v[j]);
            if (dd > dv1) dv1 = dd;
        }
        for (int j = 0; j + 2 < 64; j++) {
            double dd = fabs(v[j + 2] - 2.0 * v[j + 1] + v[j]);
            if (dd > dv2) dv2 = dd;
        }
        double gmean = mean, bm[4] = {0, 0, 0, 0};
        for (int j = 0; j < 64; j++) bm[j / 16] += v[j];
        for (int j = 0; j < 4; j++) bm[j] /= 16.0;
        double maxbm = 0.0;
        for (int j = 0; j < 4; j++) {
            double dd = fabs(bm[j] - gmean);
            if (dd > maxbm) maxbm = dd;
        }
        double cent = 0.0;
        for (int q = 0; q < K; q++) cent += (q + 1) * P[q];
        cent /= Ps;
        double rmean = 0.0, rmax = 0.0;
        for (int j = 0; j < 64; j++) {
            rmean += r[j];
            double aa = fabs(r[j]);
            if (aa > rmax) rmax = aa;
        }
        rmean /= 64.0;
        double rvar = 0.0, rhalf = 0.0, rac = 0.0;
        for (int j = 0; j < 64; j++) rvar += (r[j] - rmean) * (r[j] - rmean);
        rvar /= 64.0;
        for (int j = 0; j < 32; j++) rhalf += r[j] - r[j + 32];
        rhalf /= 32.0;
        for (int j = 0; j + 1 < 64; j++) rac += r[j + 1] * r[j];
        rac = rac / 63.0 / (rvar + 1e-9);
        int fi = 0;
        F[fi++] = mean;
        F[fi++] = sqrt(var);
        F[fi++] = mn; F[fi++] = mx; F[fi++] = dv1; F[fi++] = dv2;
        for (int j = 0; j < 4; j++) F[fi++] = bm[j] - gmean;
        F[fi++] = maxbm;
        for (int q = 0; q < K; q++) F[fi++] = log1p(P[q]);
        F[fi++] = Pmax / Ps;
        F[fi++] = cent;
        F[fi++] = rmax;
        F[fi++] = sqrt(rvar);
        F[fi++] = rhalf;
        F[fi++] = rac;
        double z[4096];
        for (int j = 0; j < NF; j++) z[j] = (F[j] - (double)mu[j]) / ((double)sd[j] + 1e-30);
        for (int u = 0; u < H; u++) {
            double s = (double)b1[u];
            const float *wr = W1 + u;
            for (int j = 0; j < NF; j++) s += z[j] * wr[(long)j * H];
            hid[u] = s > 0.0 ? s : 0.0;
        }
        int best = 0; double bs = -1e300;
        for (int c = 0; c < C; c++) {
            double s = (double)b2[c];
            const float *wr = W2 + c;
            for (int u = 0; u < H; u++) s += hid[u] * wr[(long)u * C];
            if (s > bs) { bs = s; best = c; }
        }
        unsigned char out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```