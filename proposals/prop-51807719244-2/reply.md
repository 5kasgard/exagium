```hypothesis
Family: label-anofeat — a shallow MLP on 18 hand-crafted anomaly features computed from the raw 64-byte window (mean, std, half-window mean shift, max deviation, max first/second difference, lag-1 autocorrelation, zero crossings, DFT amplitudes k=1..8, high-frequency energy ratio, second/largest amplitude ratio).
Why: the three anomaly types (spike, level shift, frequency change) each map to a couple of these statistics, so a small model on them should beat a per-byte linear table that must learn them implicitly. Inference is ~19*H flops per item, far cheaper than a 64*256*H table lookup.
Costs: training is trivially within budget; deterministic (fixed seed, single-thread numpy).
Falsifier: if dev accuracy of this family does not exceed label-linear's (and its ns/item is not lower), the features are not capturing the injected anomalies and the family should be dropped.
```
```python
"""label-anofeat: shallow MLP on hand-crafted anomaly features for 64-sample byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (computed from decoded bytes x = b/255*8-4):
  mean, std, last16-minus-first16 mean, max|x-mean|, max|diff1|, max|diff2|,
  lag-1 autocorrelation, zero-crossing count, DFT amplitudes k=1..8,
  high-frequency energy ratio (k=4..8 / k=1..8), sqrt(second-largest/largest amp^2).
Weights: int32 magic 0x41464531, d, F, H, C; float32 mu[F], sd[F], W1[F*W], b1[W];
  if H: float32 W2[H*C], b2[C]  (W = H, or C for the linear head)."""
import json, math, struct, sys

import numpy as np

H = 12
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 150
MAGIC = 0x41464531  # "AEFA"
D = 64
NF = 18


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = X.shape[0]
    m = X.mean(1)
    xc = X - m[:, None]
    s = np.sqrt((xc * xc).mean(1))
    s = np.where(s < 1e-9, 1e-9, s)
    d1 = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    t = np.arange(D)
    ang = 2.0 * math.pi * np.outer(np.arange(1, 9), t) / D
    a = (2.0 / D) * (X @ np.cos(ang).T)
    b = (2.0 / D) * (X @ np.sin(ang).T)
    amp = np.sqrt(a * a + b * b)
    e = amp * amp
    tot = e.sum(1) + 1e-30
    hi = e[:, 3:].sum(1) / tot
    best = e.argmax(1)
    e2 = e.copy()
    e2[np.arange(n), best] = -1.0
    ratio = np.sqrt(e2.max(1) / (e[np.arange(n), best] + 1e-30))
    lag1 = (xc[:, :-1] * xc[:, 1:]).sum(1) / ((xc * xc).sum(1) + 1e-30)
    zc = (np.diff(np.sign(xc), axis=1) != 0).sum(1)
    return np.column_stack([m, s, X[:, 48:].mean(1) - X[:, :16].mean(1),
                            np.abs(xc).max(1), np.abs(d1).max(1), np.abs(d2).max(1),
                            lag1, zc, amp, hi, ratio])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd < 1e-9, 1e-9, sd)
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NF, H)) * math.sqrt(6.0 / NF)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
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
                mm, v = state[i]
                mm *= 0.9
                mm += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = (struct.pack("<5i", MAGIC, D, NF, H, C)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
           + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Reads N records of 64 bytes, computes the same 18 features as train.py,
 * standardizes, applies the MLP, writes one byte (argmax class, first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 18
#define MAGIC 0x41464531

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

static int sgn(double v) { return (v > 0) - (v < 0); }

static void features(const unsigned char *b, double *F) {
    double x[D], m = 0.0;
    for (int i = 0; i < D; i++) { x[i] = b[i] / 255.0 * 8.0 - 4.0; m += x[i]; }
    m /= D;
    double s = 0.0;
    for (int i = 0; i < D; i++) { x[i] -= m; s += x[i] * x[i]; }
    s = sqrt(s / D);
    if (s < 1e-9) s = 1e-9;
    double half = 0.0, maxdev = 0.0, maxd1 = 0.0, maxd2 = 0.0, lag1 = 0.0, x2 = 0.0;
    int zc = 0;
    for (int i = 0; i < D; i++) {
        if (fabs(x[i]) > maxdev) maxdev = fabs(x[i]);
        x2 += x[i] * x[i];
    }
    for (int i = 48; i < D; i++) half += x[i];
    for (int i = 0; i < 16; i++) half -= x[i];
    for (int i = 0; i < D - 1; i++) {
        double d = x[i + 1] - x[i];
        if (fabs(d) > maxd1) maxd1 = fabs(d);
        lag1 += x[i] * x[i + 1];
        if (sgn(x[i]) != sgn(x[i + 1])) zc++;
    }
    for (int i = 0; i < D - 2; i++) {
        double d = x[i + 2] - 2.0 * x[i + 1] + x[i];
        if (fabs(d) > maxd2) maxd2 = fabs(d);
    }
    F[0] = m; F[1] = s; F[2] = half / 16.0; F[3] = maxdev; F[4] = maxd1; F[5] = maxd2;
    F[6] = lag1 / (x2 + 1e-30); F[7] = (double)zc;
    double amp[8], etot = 0.0, ehi = 0.0, eb = 0.0, es = 0.0;
    int bk = 0;
    for (int k = 1; k <= 8; k++) {
        double a = 0.0, bb = 0.0;
        for (int i = 0; i < D; i++) {
            double th = 2.0 * M_PI * k * i / D;
            a += x[i] * cos(th); bb += x[i] * sin(th);
        }
        a *= 2.0 / D; bb *= 2.0 / D;
        amp[k - 1] = sqrt(a * a + bb * bb);
        double e = amp[k - 1] * amp[k - 1];
        etot += e;
        if (k >= 4) ehi += e;
        if (e > eb) { es = eb; eb = e; bk = k - 1; }
        else if (e > es) es = e;
        F[7 + k] = amp[k - 1];
    }
    F[16] = ehi / (etot + 1e-30);
    (void)bk;
    F[17] = sqrt(es / (eb + 1e-30));
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4], W = H ? H : C;
    if (d != D || F != NF || C < 1 || C > 256 ||
        nw != 20L + 4L * (2L * F + (long)F * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 5), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * W;
    const float *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double Fv[NF];
    float acc[H > 0 ? H : C], sout[C];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, Fv);
        int WW = H ? H : C;
        for (int w = 0; w < WW; w++) {
            double a = b1[w];
            for (int j = 0; j < NF; j++) a += (float)((Fv[j] - mu[j]) / sd[j]) * W1[(long)j * WW + w];
            acc[w] = (float)a;
        }
        const float *sc;
        if (H) {
            for (int c = 0; c < C; c++) sout[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) sout[c] += h * W2[(long)u * C + c];
            }
            sc = sout;
        } else sc = acc;
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```