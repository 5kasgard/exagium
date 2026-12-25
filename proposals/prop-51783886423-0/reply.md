```hypothesis
Family: label-resfeat — a hand-crafted "residual statistics" detector for fixed-length signal windows.
Rationale: the anomalies are generative (spike, level shift, frequency change on a noisy sinusoid), so
simple window statistics separate them far better than a linear map on raw byte tables: max second
difference catches spikes, first-half vs second-half mean catches level shifts, and per-frequency DFT
power / lag autocorrelations catch frequency changes. train.py computes 20 double-precision features per
window (moments, diffs, autocorr, DFT bins k=1..6), standardizes them, and trains a 16-unit ReLU MLP
with Adam (deterministic, seed 1); infer.c recomputes the identical features in C from float32
parameters stored in a custom weights file. Failure mode: if dev accuracy does not beat the label-linear
table family (or costs more per item), the generative priors do not help and the family should be dropped.
```

```python
"""label-resfeat: hand-crafted residual-statistics features + small MLP for fixed-size byte signal windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features per 64-byte window (z-scored by global train byte mean/std): mean, std, first/second-half means,
max|z|, max|d1|, max|d2|, mean|d1|, std(d1), lag-1/lag-2 autocorrelation, and cos/sin DFT powers at k=1..6
(F=20). Standardized by train feature mean/std, then a ReLU MLP (H=16) trained with Adam, lr 3e-3, L2 1e-4,
minibatch 64, 300 epochs. Weights format: int32 magic 0x52455331, F, H, C; float32 mu, sd (byte scaling),
fmean[F], fsd[F], W1[F][W], b1[W], then if H>0 W2[H][C], b2[C] (W = H, or C for the linear case)."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 300
MAGIC = 0x52455331


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X, mu, sd):
    n = X.shape[1]
    Z = (X.astype(np.float64) - mu) / sd
    mz = Z.mean(axis=1)
    D1 = np.diff(Z, axis=1)
    D2 = np.diff(Z, 2, axis=1)
    F = [mz,
         np.sqrt(((Z - mz[:, None]) ** 2).mean(axis=1)),
         Z[:, :n // 2].mean(axis=1),
         Z[:, n // 2:].mean(axis=1),
         np.abs(Z).max(axis=1),
         np.abs(D1).max(axis=1),
         np.abs(D2).max(axis=1),
         np.abs(D1).mean(axis=1),
         D1.std(axis=1),
         (Z[:, :-1] * Z[:, 1:]).mean(axis=1),
         (Z[:, :-2] * Z[:, 2:]).mean(axis=1)]
    idx = np.arange(n)
    for k in range(1, 7):
        ang = -2.0 * math.pi * k * idx / n
        F.append((Z * np.cos(ang)).mean(axis=1))
        F.append((Z * np.sin(ang)).mean(axis=1))
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    mu32 = np.float32(X.astype(np.float64).mean())
    sd32 = np.float32(X.astype(np.float64).std())
    mu, sd = float(mu32), float(sd32) or 1.0
    Feat = features(X, mu, sd)
    F = Feat.shape[1]
    fm, fs = Feat.mean(axis=0), Feat.std(axis=0)
    fs = np.where(fs == 0.0, 1.0, fs)
    Z = ((Feat - fm) / fs).astype(np.float64)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W = H if H else C
    if H:
        W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float64)
        b1 = np.zeros(H)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
        b2 = np.zeros(C)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((F, C)); b1 = np.zeros(C)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return P / len(yy)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0.0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(axis=0), h.T @ g + L2 * W2, g.sum(axis=0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += np.array([mu32, sd32], dtype="<f4").tobytes()
    out += fm.astype("<f4").tobytes() + fs.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat infer: ./infer weights.bin in.rec N
 * Recomputes the same 20 residual-statistics features per 64-sample window as train.py (see format there),
 * standardizes, runs the ReLU MLP forward, writes one byte (argmax class, first max wins) per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 32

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, F, H, C;
    memcpy(&mg, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (mg != 0x52455331 || F < 1 || F > MAXF || C < 1 || C > 256 || H < 0) { fprintf(stderr, "bad weights\n"); return 3; }
    long W = H ? H : C;
    long want = 16 + 4L * (2 + 2L * F + F * W + W + (H ? (long)H * C + C : 0));
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(wb + 16);
    double mu = p[0], sd = p[1] != 0.0f ? (double)p[1] : 1.0;
    const float *fm = p + 2, *fs = fm + F;
    const float *W1 = fs + F, *b1 = W1 + (long)F * W;
    const float *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[MAXF], acc[256];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != F * 0 + (int)k) { /* length checked below */ }
        int d = (int)k, n = d;
        if (n < 4) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        double z[512];
        if (n > 512) { fprintf(stderr, "item too long\n"); return 3; }
        for (int j = 0; j < n; j++) z[j] = ((double)xi[j] - mu) / sd;
        double mz = 0.0;
        for (int j = 0; j < n; j++) mz += z[j];
        mz /= n;
        double v = 0.0;
        for (int j = 0; j < n; j++) v += (z[j] - mz) * (z[j] - mz);
        double stdz = sqrt(v / n);
        double m1 = 0.0, m2 = 0.0, maxaz = 0.0;
        for (int j = 0; j < n / 2; j++) m1 += z[j];
        for (int j = n / 2; j < n; j++) m2 += z[j];
        m1 /= (n / 2); m2 /= (n - n / 2);
        for (int j = 0; j < n; j++) { double a = fabs(z[j]); if (a > maxaz) maxaz = a; }
        int nd1 = n - 1, nd2 = n - 2;
        double maxd1 = 0.0, maxd2 = 0.0, sad1 = 0.0, sd1m = 0.0, sq = 0.0;
        double d1[512];
        for (int j = 0; j < nd1; j++) {
            d1[j] = z[j + 1] - z[j];
            double a = fabs(d1[j]); if (a > maxd1) maxd1 = a;
            sad1 += a; sd1m += d1[j];
        }
        sd1m /= nd1;
        for (int j = 0; j < nd1; j++) sq += (d1[j] - sd1m) * (d1[j] - sd1m);
        double stdd1 = sqrt(sq / nd1);
        for (int j = 0; j < nd2; j++) {
            double dd = z[j + 2] - 2.0 * z[j + 1] + z[j];
            double a = fabs(dd); if (a > maxd2) maxd2 = a;
        }
        double ac1 = 0.0, ac2 = 0.0;
        for (int j = 0; j < n - 1; j++) ac1 += z[j] * z[j + 1];
        for (int j = 0; j < n - 2; j++) ac2 += z[j] * z[j + 2];
        ac1 /= n; ac2 /= n;
        int f = 0;
        fv[f++] = mz; fv[f++] = stdz; fv[f++] = m1; fv[f++] = m2; fv[f++] = maxaz;
        fv[f++] = maxd1; fv[f++] = maxd2; fv[f++] = sad1 / nd1; fv[f++] = stdd1;
        fv[f++] = ac1; fv[f++] = ac2;
        for (int kk = 1; kk <= 6; kk++) {
            double cr = 0.0, ci = 0.0;
            for (int j = 0; j < n; j++) {
                double ang = -2.0 * M_PI * kk * j / n;
                cr += z[j] * cos(ang); ci += z[j] * sin(ang);
            }
            fv[f++] = cr / n; fv[f++] = ci / n;
        }
        if (f != F) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        double zin[MAXF];
        for (int j = 0; j < F; j++) zin[j] = (fv[j] - (double)fm[j]) / ((double)fs[j] != 0.0 ? (double)fs[j] : 1.0);
        const double *sc;
        if (H) {
            double h[256];
            for (int u = 0; u < H; u++) {
                double a = (double)b1[u];
                for (int j = 0; j < F; j++) a += zin[j] * (double)W1[(long)j * H + u];
                h[u] = a > 0.0 ? a : 0.0;
            }
            for (int c = 0; c < C; c++) {
                double s = (double)b2[c];
                for (int u = 0; u < H; u++) s += h[u] * (double)W2[(long)u * C + c];
                acc[c] = s;
            }
        } else {
            for (int c = 0; c < C; c++) {
                double s = (double)b1[c];
                for (int j = 0; j < F; j++) s += zin[j] * (double)W1[(long)j * W + c];
                acc[c] = s;
            }
        }
        sc = acc;
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```