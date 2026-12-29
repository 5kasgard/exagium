```hypothesis
Family: label-featmlp — a small handcrafted-feature MLP for anomaly windows. Instead of a per-byte
lookup table, train.py extracts 10 interpretable window statistics (mean, std, slope, residual RMSE
from the best-fit line, max first difference, mean squared second difference (frequency-change proxy),
lag-1 autocorrelation, max, min, and max per-position z-score against training position statistics),
standardizes them, and fits a 16-unit ReLU MLP. The injected anomalies (spikes, level shifts,
frequency changes) are precisely what these statistics measure, so a low-dimensional classifier on
them should beat the 64-input linear table, whose capacity is wasted on the smooth carrier waveform.
Inference costs ~64 fused ops for features plus a 10x16x2 MLP, comparable to or cheaper than the
d*W table scan. Falsification: if dev accuracy of the feature MLP is <= label-linear's dev accuracy,
the handcrafted features do not capture the anomaly modes and the family is dropped.
```

```python
"""label-featmlp: handcrafted anomaly features + small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1)
Features per 64-byte window (x = byte*8/255 - 4): mean, std, slope of best-fit line,
RMSE of residuals from that line, max |first difference|, mean squared second difference,
lag-1 autocorrelation, max, min, and max per-position |z| (position stats from training data).
weights.bin: int32 magic 0x46524D31, d, F, H, C; then float32 pos_mu[d], pos_sd[d],
feat_mu[F], feat_sd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100
MAGIC = 0x46524D31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def base_feats(Xf, j, jm, jden):
    m = Xf.mean(axis=1)
    xc = Xf - m[:, None]
    s = np.sqrt((xc * xc).mean(axis=1))
    slope = (xc * (j - jm)).sum(axis=1) / jden
    resid = Xf - (m[:, None] + slope[:, None] * (j - jm))
    rmse = np.sqrt((resid * resid).mean(axis=1))
    dif = np.diff(Xf, axis=1)
    maxd = np.abs(dif).max(axis=1)
    d2 = np.diff(Xf, 2, axis=1)
    hf = (d2 * d2).mean(axis=1)
    den = (xc * xc).sum(axis=1)
    den[den == 0] = 1.0
    lag1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / den
    return np.stack([m, s, slope, rmse, maxd, hf, lag1, Xf.max(axis=1), Xf.min(axis=1)], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Xf = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    j = np.arange(d, dtype=np.float64)
    jm = j.mean()
    jden = ((j - jm) * (j - jm)).sum()
    F0 = base_feats(Xf, j, jm, jden)                      # n x 9
    pos_mu = Xf.mean(axis=0)
    pos_sd = Xf.std(axis=0)
    pos_sd[pos_sd == 0] = 1.0
    z = np.abs((Xf - pos_mu) / pos_sd).max(axis=1)        # max per-position z
    F = np.concatenate([F0, z[:, None]], axis=1)          # n x 10
    fmu, fsd = F.mean(axis=0), F.std(axis=0)
    fsd[fsd == 0] = 1.0
    Z = ((F - fmu) / fsd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    Fd = Z.shape[1]
    W1 = (rng.uniform(-1, 1, (Fd, H)) * math.sqrt(6.0 / Fd)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            zz, yy = Z[idx], y[idx]
            a = zz @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [zz.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<5i", MAGIC, d, Fd, H, C)
    out += pos_mu.astype("<f4").tobytes() + pos_sd.astype("<f4").tobytes()
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featmlp: ./infer weights.bin in.rec N
 * Reads N records of d bytes each, computes the same features as train.py in double,
 * runs the stored ReLU MLP, writes N one-byte class labels (4-byte LE length + byte). */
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

static void put_rec(FILE *f, unsigned char c) {
    unsigned char h[4] = {1, 0, 0, 0};
    fwrite(h, 1, 4, f); fwrite(&c, 1, 1, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x46524D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4];
    if (d < 3 || F != 10 || H < 1 || C != 2 ||
        nw != 20L + 4L * (2L * d + 2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *pmu = (const float *)(hd + 5), *psd = pmu + d;
    const float *fmu = psd + d, *fsd = fmu + F;
    const float *W1 = fsd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const double JM = (d - 1) / 2.0;
    const double JDEN = (double)d * (d * d - 1) / 12.0;
    double *Xf = malloc(sizeof(double) * d);
    double *zc = malloc(sizeof(double) * d);
    double *resid = malloc(sizeof(double) * d);
    float *feat = malloc(sizeof(float) * F);
    float *hid = malloc(sizeof(float) * H);
    float sc[2];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        const unsigned char *r = x + pos + 4; pos += 4 + k;
        double m = 0.0;
        for (int a = 0; a < d; a++) { Xf[a] = (double)r[a] * (8.0 / 255.0) - 4.0; m += Xf[a]; }
        m /= d;
        for (int a = 0; a < d; a++) zc[a] = Xf[a] - m;
        double s = 0.0;
        for (int a = 0; a < d; a++) s += zc[a] * zc[a];
        double sd = s / d; if (sd < 0) sd = 0;
        sd = sd > 0 ? sqrt(sd) : 0.0;
        double slope = 0.0;
        for (int a = 0; a < d; a++) slope += zc[a] * ((double)a - JM);
        slope /= JDEN;
        double rm = 0.0;
        for (int a = 0; a < d; a++) {
            resid[a] = Xf[a] - (m + slope * ((double)a - JM));
            rm += resid[a] * resid[a];
        }
        rm = rm / d; rm = rm > 0 ? sqrt(rm) : 0.0;
        double maxd = 0.0;
        for (int a = 0; a + 1 < d; a++) {
            double df = Xf[a + 1] - Xf[a];
            if (df < 0) df = -df;
            if (df > maxd) maxd = df;
        }
        double hf = 0.0;
        for (int a = 0; a + 2 < d; a++) {
            double dd = Xf[a] - 2.0 * Xf[a + 1] + Xf[a + 2];
            hf += dd * dd;
        }
        hf /= (d - 2);
        double lag1 = 0.0;
        for (int a = 0; a + 1 < d; a++) lag1 += zc[a] * zc[a + 1];
        lag1 = s > 0 ? lag1 / s : 0.0;
        double mx = Xf[0], mn = Xf[0], mz = 0.0;
        for (int a = 0; a < d; a++) {
            if (Xf[a] > mx) mx = Xf[a];
            if (Xf[a] < mn) mn = Xf[a];
            double z = (Xf[a] - (double)pmu[a]) / (double)psd[a];
            if (z < 0) z = -z;
            if (z > mz) mz = z;
        }
        feat[0] = (float)m; feat[1] = (float)sd; feat[2] = (float)slope; feat[3] = (float)rm;
        feat[4] = (float)maxd; feat[5] = (float)hf; feat[6] = (float)lag1;
        feat[7] = (float)mx; feat[8] = (float)mn; feat[9] = (float)mz;
        for (int a = 0; a < F; a++) feat[a] = (feat[a] - (float)fmu[a]) / (float)fsd[a];
        for (int u = 0; u < H; u++) {
            float a2 = b1[u];
            for (int a = 0; a < F; a++) a2 += feat[a] * W1[(long)a * H + u];
            hid[u] = a2 > 0.0f ? a2 : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float v = b2[c];
            for (int u = 0; u < H; u++) v += hid[u] * W2[(long)u * C + c];
            sc[c] = v;
        }
        put_rec(stdout, sc[1] > sc[0] ? 1 : 0);
    }
    return 0;
}
```