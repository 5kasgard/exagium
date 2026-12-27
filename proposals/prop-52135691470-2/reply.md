```hypothesis
Family: feat-mlp-anom — hand-crafted time-domain anomaly features (mean/std, first/second difference
stats, residual-from-neighbour-average stats, per-half means, per-quarter std and mean|diff|,
Goertzel magnitudes at 4 frequencies, range, zero-crossings) fed to a 23→16→2 ReLU MLP with
class-weighted Adam. The three injected anomaly types each leave a distinct signature in these
cheap features (spike → huge second diff / residual max; level shift → half-mean gap; frequency
change → Goertzel spread and quarter-wise diff stats), so a small MLP on them should beat
label-linear (raw byte tables, 0.9595 @ 2394) at similar or lower cost: feature extraction is a
single O(64) pass plus a 23×16 dot product (~2–3k instr/item). Failure mode: if the MLP on these
features scores ≤ 0.96 on dev, the features miss the anomaly signatures and the family is dead.
Prior art (anofeat 0.9815, featmlp 0.9805) suggests engineered features are the right lever here.
```

```python
"""feat-mlp-anom: engineered anomaly features + small ReLU MLP for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (computed on raw byte values, float64): mean, std, mean|d1|, max|d1|, max|d2|, mean|d2|,
max|r| (r_t = x_t - (x_{t-1}+x_{t+1})/2), std(r), mean first/second half, per-quarter std (4),
per-quarter mean|d1| (4), Goertzel magnitudes at k=2,4,8,16, range, zero-crossings of d1, mean d1.
F=23 features, standardized with train mu/sd. Weights file:
int32 magic 0x414D4631, D, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
H = 16
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 300
POS_W = 3.0  # class weight for the rare positive class


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    Xd = X.astype(np.float64)
    d1 = Xd[:, 1:] - Xd[:, :-1]
    d2 = Xd[:, 2:] - 2.0 * Xd[:, 1:-1] + Xd[:, :-2]
    r = Xd[:, 1:-1] - 0.5 * (Xd[:, :-2] + Xd[:, 2:])
    F = [Xd.mean(1), Xd.std(1),
         np.abs(d1).mean(1), np.abs(d1).max(1),
         np.abs(d2).max(1), np.abs(d2).mean(1),
         np.abs(r).max(1), r.std(1),
         Xd[:, :32].mean(1), Xd[:, 32:].mean(1)]
    for q in range(4):
        F.append(Xd[:, q * 16:(q + 1) * 16].std(1))
    for q in range(4):
        F.append(np.abs(Xd[:, q * 16 + 1:(q + 1) * 16] - Xd[:, q * 16:(q + 1) * 16 - 1]).mean(1))
    t = np.arange(64, dtype=np.float64)
    for k in (2, 4, 8, 16):
        ang = 2.0 * math.pi * k * t / 64.0
        sc, si = Xd @ np.cos(ang) / 64.0, Xd @ np.sin(ang) / 64.0
        F.append(np.sqrt(sc * sc + si * si))
    F.append(Xd.max(1) - Xd.min(1))
    F.append((d1[:, :-1] * d1[:, 1:] < 0).sum(1).astype(np.float64))
    F.append(d1.mean(1))
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    D = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Zraw = feats(X)
    mu, sd = Zraw.mean(0), Zraw.std(0)
    sd[sd < 1e-6] = 1.0
    Z = ((Zraw - mu) / sd).astype(np.float32)
    n, Fd = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (Fd, H)) * math.sqrt(6.0 / Fd)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    sw = np.where(y == 1, POS_W, 1.0).astype(np.float32)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, w = Z[idx], y[idx], sw[idx]
            wsum = w.sum()

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P * (w / wsum)[:, None]).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x414D4631, D, Fd, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-mlp-anom: ./infer weights.bin in.rec N
 * Recomputes the 23 engineered features per 64-byte record in double (mirroring train.py),
 * standardizes, runs the 23->16->2 ReLU MLP, writes one class byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 32
#define MAXH 64
#define MAXC 4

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || (wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24) != 0x414D4631u) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t D, F, H, C;
    memcpy(&D, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&H, wb + 12, 4); memcpy(&C, wb + 16 - 16 + 12 + 4, 0); /* placeholder */
    memcpy(&D, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&H, wb + 12, 4); memcpy(&C, wb + 16 - 4, 4);
    /* header is magic,D,F,H,C: magic 4 + 4*4 = 20 bytes */
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&C, wb + 16, 4);
    if (D < 3 || D > 4096 || F < 1 || F > MAXF || H < 1 || H > MAXH || C < 1 || C > MAXC) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long want = 20 + 4L * (2L * F + (long)F * H + H + (long)H * C + C);
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 20);
    const float *sd = mu + F;
    const float *W1 = sd + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[MAXF], acc[MAXH], s[MAXC];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double d1[MAXF + 8], d2[MAXF + 8], r[MAXF + 8];
        double mean = 0.0, m2 = 0.0, ad1 = 0.0, md1 = 0.0, ad2 = 0.0, md2 = 0.0, ar = 0.0, mr = 0.0;
        double h1m = 0.0, h2m = 0.0, rng = 0.0, zc = 0.0, d1m = 0.0;
        double qstd[4] = {0, 0, 0, 0}, qd1[4] = {0, 0, 0, 0}, gsc[4] = {0, 0, 0, 0}, gsi[4] = {0, 0, 0, 0};
        double mn = 1e30, mx = -1e30;
        int n2 = D - 2;
        for (int j = 0; j < D; j++) {
            double v = xi[j];
            mean += v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        mean /= D;
        for (int j = 0; j < D; j++) { double v = xi[j] - mean; m2 += v * v; }
        for (int j = 0; j < D - 1; j++) {
            d1[j] = (double)xi[j + 1] - xi[j];
            double a = fabs(d1[j]);
            ad1 += a; if (a > md1) md1 = a;
            d1m += d1[j];
            if (j < D - 2) {
                d2[j] = (double)xi[j + 2] - 2.0 * xi[j + 1] + xi[j];
                r[j] = (double)xi[j + 1] - 0.5 * (xi[j] + xi[j + 2]);
                double b = fabs(d2[j]), c = fabs(r[j]);
                ad2 += b; if (b > md2) md2 = b;
                ar += c; if (c > mr) mr = c;
            }
        }
        ad1 /= D - 1; ad2 /= n2; ar /= n2; d1m /= D - 1;
        for (int j = 0; j < n2; j++) { double v = r[j] - (ad2 * 0.0); double rr = r[j]; double dv = rr - 0.0; m2 += 0.0; mr += 0.0; (void)dv; }
        /* std of r and of x */
        double rs = 0.0, rm = 0.0;
        for (int j = 0; j < n2; j++) rm += r[j];
        rm /= n2;
        for (int j = 0; j < n2; j++) rs += (r[j] - rm) * (r[j] - rm);
        rs = sqrt(rs / n2);
        double xsd = sqrt(m2 / D);
        for (int j = 0; j < D / 2; j++) { h1m += xi[j]; h2m += xi[j + D / 2]; }
        h1m /= D / 2; h2m /= D / 2;
        for (int q = 0; q < 4; q++) {
            double sm = 0.0, sq = 0.0, ad = 0.0;
            int b0 = q * (D / 4), bl = D / 4;
            for (int j = 0; j < bl; j++) sm += xi[b0 + j];
            sm /= bl;
            for (int j = 0; j < bl; j++) { double v = xi[b0 + j] - sm; sq += v * v; }
            qstd[q] = sqrt(sq / bl);
            for (int j = 1; j < bl; j++) ad += fabs((double)xi[b0 + j] - xi[b0 + j - 1]);
            qd1[q] = ad / (bl - 1);
        }
        for (int kk = 0; kk < 4; kk++) {
            double f = 2.0, fm = 0.0;
            if (kk == 1) f = 4.0; else if (kk == 2) f = 8.0; else if (kk == 3) f = 16.0;
            for (int j = 0; j < D; j++) {
                double ang = 2.0 * M_PI * f * j / D;
                gsc[kk] += xi[j] * cos(ang);
                gsi[kk] += xi[j] * sin(ang);
            }
            (void)fm;
            gsc[kk] /= D; gsi[kk] /= D;
        }
        for (int j = 0; j < D - 2; j++) if (d1[j] * d1[j + 1] < 0) zc += 1.0;
        double fv[MAXF];
        int fi = 0;
        fv[fi++] = mean; fv[fi++] = xsd;
        fv[fi++] = ad1; fv[fi++] = md1;
        fv[fi++] = md2; fv[fi++] = ad2;
        fv[fi++] = mr; fv[fi++] = rs;
        fv[fi++] = h1m; fv[fi++] = h2m;
        for (int q = 0; q < 4; q++) fv[fi++] = qstd[q];
        for (int q = 0; q < 4; q++) fv[fi++] = qd1[q];
        for (int kk = 0; kk < 4; kk++) fv[fi++] = sqrt(gsc[kk] * gsc[kk] + gsi[kk] * gsi[kk]);
        fv[fi++] = mx - mn;
        fv[fi++] = zc;
        fv[fi++] = d1m;
        if (fi != F) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        rng = 0.0; (void)rng;
        for (int j = 0; j < F; j++)
            z[j] = (float)((fv[j] - (double)mu[j]) / (double)sd[j]);
        for (int h = 0; h < H; h++) {
            double a = (double)b1[h];
            const float *wr = W1 + (long)h * F;
            for (int j = 0; j < F; j++) a += (double)z[j] * wr[j];
            acc[h] = (float)(a > 0.0 ? a : 0.0);
        }
        for (int c = 0; c < C; c++) {
            double v = (double)b2[c];
            for (int h = 0; h < H; h++) v += (double)acc[h] * W2[(long)h * C + c];
            s[c] = (float)v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char rec[1] = {best};
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```