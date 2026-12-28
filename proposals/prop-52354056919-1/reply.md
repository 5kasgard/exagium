```hypothesis
Family: label-anofeat-mlp — hand-crafted anomaly features (window mean/std, first/second-difference
magnitudes, spike score = max deviation from the 3-point average, best level-shift split via prefix
means, frequency-change ratios across halves and blocks) standardized, then a small ReLU MLP (H=16).
Why: the injected anomalies (spike ±8sd, +6sd level shift, frequency change) are nearly linearly
separable in these features, so a 21->16->2 MLP should reach ~0.98 like feat-mlp/resmlp, but infer.c
costs only a few hundred feature ops + ~400 MACs (~2k instr/item), well under the 56k resmlp point
and comparable accuracy at ~25x lower cost. Failure mode: if features saturate below label-linear
(<0.96) or the level/frequency features misfire, the MLP cannot recover and we lose to the front.
```

```python
"""Anomaly feature MLP for the 64-byte anomaly-window task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
21 hand-crafted features per window, standardized; H=16 ReLU MLP, softmax, Adam.
Weights format: int32 magic 0x31464E41, F, H, C; float32 fmean[F], fsd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, struct, sys

import numpy as np

F, H, SEED, LR, L2, BATCH, EPOCHS = 21, 16, 1, 3e-3, 1e-4, 64, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    """X: (n,64) float64 decoded samples. Returns (n,F) float64."""
    n = X.shape[0]
    d1 = np.diff(X, axis=1)                      # (n,63)
    d2 = np.diff(X, 2, axis=1)                   # (n,62)
    mu = X.mean(axis=1)
    sd = X.std(axis=1) + 1e-9
    mid = (X[:, :-2] + X[:, 2:]) * 0.5
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(X, axis=1)], axis=1)  # (n,65)
    ts = np.arange(8, 57)
    L = cs[:, ts] / ts
    R = (cs[:, 64:65] - cs[:, ts]) / (64 - ts)
    a1 = np.abs(d1[:, :32]).mean(axis=1)
    a2 = np.abs(d1[:, 32:]).mean(axis=1)
    s1 = X[:, :32].std(axis=1)
    s2 = X[:, 32:].std(axis=1)
    bm = X.reshape(n, 4, 16).mean(axis=2)        # (n,4)
    bs = X.reshape(n, 4, 16).std(axis=2)         # (n,4)
    cols = [
        mu,
        sd,
        np.abs(d1).mean(axis=1),
        np.abs(d1).max(axis=1),
        np.abs(d2).max(axis=1),
        np.abs(X - mu[:, None]).max(axis=1),
        np.abs(X[:, 1:-1] - mid).max(axis=1) / sd,
        np.abs(L - R).max(axis=1) / sd,
        np.maximum(a1, a2) / (np.minimum(a1, a2) + 1e-9),
        np.maximum(s1, s2) / (np.minimum(s1, s2) + 1e-9),
        np.abs(X[:, 63] - X[:, 0]) / sd,
        bm[:, 0], bm[:, 1], bm[:, 2], bm[:, 3],
        bs[:, 0], bs[:, 1], bs[:, 2], bs[:, 3],
        np.abs(bm[:, 0] - bm[:, 1]) / sd,
        np.abs(bm[:, 1] - bm[:, 2]) / sd,
        np.abs(bm[:, 2] - bm[:, 3]) / sd,
    ]
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    Z = feats(X)
    fm = Z.mean(axis=0)
    fs = Z.std(axis=0)
    fs[fs == 0] = 1.0
    Z = ((Z - fm) / fs).astype(np.float32)
    n, Fd = Z.shape
    assert Fd == F
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (Fd, H)) * np.sqrt(6.0 / Fd)).astype(np.float32)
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
            h = np.maximum(a, 0.0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(axis=0), h.T @ g + L2 * W2, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31464E41, F, H, C)
    out += fm.astype("<f4").tobytes() + fs.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat-mlp: ./infer weights.bin in.rec N
 * Reads 64-byte records, computes the same 21 features as train.py, standardizes, runs a
 * F->H->C ReLU MLP, writes one byte (argmax class, first max wins) per record.
 * Format: int32 magic 0x31464E41, F, H, C; float32 fmean[F], fsd[F], W1[F][H], b1[H], W2[H][C], b2[C]. */
#include <math.h>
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 21 || H < 1 || C != 2 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fm = (const float *)(hd + 4), *fs = fm + F;
    const float *W1 = fs + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * F);
    float *acc = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        const unsigned char *r = x + pos + 4; pos += 4 + k;
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double X[64], cs[65];
        cs[0] = 0.0;
        for (int t = 0; t < 64; t++) {
            X[t] = (double)r[t] * (8.0 / 255.0) - 4.0;
            cs[t + 1] = cs[t] + X[t];
        }
        double mu = cs[64] / 64.0, var = 0.0;
        for (int t = 0; t < 64; t++) var += (X[t] - mu) * (X[t] - mu);
        double sd = sqrt(var / 64.0) + 1e-9;
        double mabsd1 = 0.0, maxd1 = 0.0, maxd2 = 0.0, maxdev = 0.0, spike = 0.0, level = 0.0;
        double a1 = 0.0, a2 = 0.0, v1 = 0.0, v2 = 0.0, mu1 = 0.0, mu2 = 0.0;
        for (int t = 0; t < 63; t++) {
            double d1 = X[t + 1] - X[t];
            double ad = fabs(d1);
            if (ad > maxd1) maxd1 = ad;
            mabsd1 += ad;
            if (t < 32) { a1 += ad; mu1 += X[t]; v1 += X[t] * X[t]; }
            else { a2 += ad; mu2 += X[t]; v2 += X[t] * X[t]; }
            if (t < 62) {
                double d2v = fabs(X[t + 2] - 2.0 * X[t + 1] + X[t]);
                if (d2v > maxd2) maxd2 = d2v;
            }
        }
        mabsd1 /= 63.0; a1 /= 32.0; a2 /= 31.0;
        mu1 /= 32.0; mu2 /= 32.0;
        v1 = v1 / 32.0 - mu1 * mu1; v2 = v2 / 32.0 - mu2 * mu2;
        double s1 = sqrt(v1 > 0 ? v1 : 0), s2 = sqrt(v2 > 0 ? v2 : 0);
        for (int t = 0; t < 64; t++) {
            double dv = fabs(X[t] - mu);
            if (dv > maxdev) maxdev = dv;
            if (t >= 1 && t <= 62) {
                double sv = fabs(X[t] - 0.5 * (X[t - 1] + X[t + 1]));
                if (sv > spike) spike = sv;
            }
        }
        spike /= sd;
        for (int t = 8; t <= 56; t++) {
            double L = cs[t] / t, R = (cs[64] - cs[t]) / (64 - t);
            double lv = fabs(L - R) / sd;
            if (lv > level) level = lv;
        }
        double bm[4] = {0, 0, 0, 0}, bs[4];
        for (int b = 0; b < 4; b++) {
            double s3 = 0.0;
            for (int t = b * 16; t < (b + 1) * 16; t++) { bm[b] += X[t]; s3 += X[t] * X[t]; }
            bm[b] /= 16.0;
            double vv = s3 / 16.0 - bm[b] * bm[b];
            bs[b] = sqrt(vv > 0 ? vv : 0);
        }
        double raw[21] = {
            mu, sd, mabsd1, maxd1, maxd2, maxdev, spike, level,
            fmax(a1, a2) / (fmin(a1, a2) + 1e-9),
            fmax(s1, s2) / (fmin(s1, s2) + 1e-9),
            fabs(X[63] - X[0]) / sd,
            bm[0], bm[1], bm[2], bm[3], bs[0], bs[1], bs[2], bs[3],
            fabs(bm[0] - bm[1]) / sd, fabs(bm[1] - bm[2]) / sd
        };
        for (int j = 0; j < F; j++) {
            double z = (raw[j] - (double)fm[j]) / ((double)fs[j] == 0.0f ? 1.0 : (double)fs[j]);
            double a = (double)b1[0];
            (void)z; /* placeholder to keep fv layout explicit */
            fv[j] = z;
        }
        for (int u = 0; u < H; u++) {
            double a = (double)b1[u];
            for (int j = 0; j < F; j++) a += fv[j] * (double)W1[(long)j * H + u];
            acc[u] = (float)(a > 0.0 ? a : 0.0);
        }
        for (int c = 0; c < C; c++) {
            double v = (double)b2[c];
            for (int u = 0; u < H; u++) v += (double)acc[u] * (double)W2[(long)u * C + c];
            s[c] = (float)v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```