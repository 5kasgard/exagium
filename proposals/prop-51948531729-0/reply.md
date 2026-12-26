```hypothesis
Family: label-winfeat — hand-crafted window statistics (mean, spread, first/second-difference extremes, split-point mean shift, per-half zero-crossing rates, and per-half/full-window DFT magnitudes at bins 1..8) fed to a small ReLU MLP.
Why: label-linear's per-byte tables see no temporal structure, so a noisy sinusoid window looks like any other; the three injected anomaly types each have a distinctive signature in these features — spike => huge |first/second difference|, level shift => split-mean shift and edge difference, frequency change => zero-crossing-rate shift and moved DFT peak between halves. A 16-unit MLP on ~33 standardized features should separate them far better than a linear byte-table model, at comparable or lower per-item cost (a few hundred fused multiply-adds plus 24 short DFTs vs 64 table lookups × W).
Falsification: if dev accuracy does not beat label-linear (or the majority floor of ~90%), the features do not capture the injected anomaly types and the family should be dropped; byte-identical retraining and exact N-record output are required regardless.
```

```python
"""Window-statistics family for label tasks with fixed-size temporal byte items ("label-winfeat").
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each window is decoded to doubles (b*8/255-4) and reduced to 33 features: mean, sd, max|d1|, rms(d1),
max|d2|, max split-point mean shift (s=16..48 step 4), mean(last 8)-mean(first 8), zero-crossing rate of
each half, DFT magnitudes (bins 1..8) of the full window and of each half. A 16-hidden-unit ReLU MLP
(Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n))) is trained on standardized features.
Weights format: int32 magic 0x57464531, F, H, C; float32 fmu[F], fsd[F], W1[F*W], b1[W], and if H:
float32 W2[H*C], b2[C] (W = H, or C when H = 0). infer.c recomputes the same features."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x57464531
NF = 33


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def mags(y, L):
    t = np.arange(L)
    out = []
    for k in range(1, 9):
        c = np.cos(2 * np.pi * k * t / L)
        s = np.sin(2 * np.pi * k * t / L)
        out.append(np.hypot(y @ c, y @ s) / L)
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    h = (d + 1) // 2
    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    mu = x.mean(1)
    sd = x.std(1)
    cols = [mu, sd, np.abs(d1).max(1), np.sqrt((d1 * d1).mean(1)), np.abs(d2).max(1)]
    best = np.zeros(n)
    for s in range(16, 49, 4):
        if s <= d - 16:
            best = np.maximum(best, np.abs(x[:, :s].mean(1) - x[:, s:].mean(1)))
    cols.append(best)
    cols.append(x[:, -8:].mean(1) - x[:, :8].mean(1))
    sg = (x >= mu[:, None]).astype(np.int8)
    cols.append(np.abs(np.diff(sg[:, :h], axis=1)).sum(1) / (h - 1))
    cols.append(np.abs(np.diff(sg[:, h:], axis=1)).sum(1) / (d - h - 1))
    cols += mags(x, d)
    cols += mags(x[:, :h], h)
    cols += mags(x[:, d - h:], d - h)
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    fmu = F.mean(0)
    fsd = F.std(0)
    fsd = np.where(fsd < 1e-8, 1.0, fsd)
    Z = (F - fmu) / fsd
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W1 = rng.uniform(-1, 1, (NF, H)) * math.sqrt(6.0 / NF)
    b1 = np.zeros(H)
    W2 = rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            hh = np.maximum(a, 0)
            S = hh @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = P / len(yy)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hh.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, NF, H, C)
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Window-statistics family for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format (see train.py): int32 magic 0x57464531, F(=33), H, C; float32 fmu[F], fsd[F],
 * W1[F*W], b1[W], and if H: float32 W2[H*C], b2[C]. Features are recomputed here in double. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846
#define NF 33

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

static double fx[4096];

static void mags(const double *y, int L, double *out) {
    for (int k = 1; k <= 8; k++) {
        double re = 0, im = 0;
        for (int t = 0; t < L; t++) {
            double a = 2.0 * PI * k * t / L;
            re += y[t] * cos(a); im += y[t] * sin(a);
        }
        out[k - 1] = sqrt(re * re + im * im) / L;
    }
}

static void compute_features(const unsigned char *b, double *f, int d) {
    for (int i = 0; i < d; i++) fx[i] = b[i] * (8.0 / 255.0) - 4.0;
    double mu = 0;
    for (int i = 0; i < d; i++) mu += fx[i];
    mu /= d;
    double sd = 0;
    for (int i = 0; i < d; i++) { double t = fx[i] - mu; sd += t * t; }
    sd = sqrt(sd / d);
    double m1a = 0, rms = 0, m2a = 0;
    for (int i = 0; i < d - 1; i++) {
        double dd = fx[i + 1] - fx[i];
        if (fabs(dd) > m1a) m1a = fabs(dd);
        rms += dd * dd;
    }
    rms = sqrt(rms / (d - 1));
    for (int i = 0; i < d - 2; i++) {
        double dd = fx[i + 2] - 2 * fx[i + 1] + fx[i];
        if (fabs(dd) > m2a) m2a = fabs(dd);
    }
    double best = 0;
    for (int s = 16; s <= 48 && s <= d - 16; s += 4) {
        double a = 0, c = 0;
        for (int i = 0; i < s; i++) a += fx[i];
        for (int i = s; i < d; i++) c += fx[i];
        a /= s; c /= (d - s);
        if (fabs(a - c) > best) best = fabs(a - c);
    }
    double e8 = 0, s8 = 0;
    for (int i = d - 8; i < d; i++) e8 += fx[i];
    for (int i = 0; i < 8; i++) s8 += fx[i];
    int h = (d + 1) / 2, z1 = 0, z2 = 0;
    for (int i = 1; i < h; i++) if ((fx[i] >= mu) != (fx[i - 1] >= mu)) z1++;
    for (int i = h + 1; i < d; i++) if ((fx[i] >= mu) != (fx[i - 1] >= mu)) z2++;
    double of[8], o1[8], o2[8];
    mags(fx, d, of);
    mags(fx, h, o1);
    mags(fx + d - h, d - h, o2);
    int p = 0;
    f[p++] = mu; f[p++] = sd; f[p++] = m1a; f[p++] = rms; f[p++] = m2a; f[p++] = best;
    f[p++] = e8 / 8 - s8 / 8;
    f[p++] = (double)z1 / (h - 1);
    f[p++] = (double)z2 / (d - h - 1);
    for (int i = 0; i < 8; i++) f[p++] = of[i];
    for (int i = 0; i < 8; i++) f[p++] = o1[i];
    for (int i = 0; i < 8; i++) f[p++] = o2[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x57464531) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3], W = H ? H : C, d = 0;
    if (F != NF || C < 1 || C > 256 || H < 0 || H > 256 || nw != 16 + 4L * (F + F + (long)F * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fmu = (const float *)(hd + 4), *fsd = fmu + F;
    const float *W1 = fsd + F, *b1 = W1 + (long)F * W;
    const float *W2 = b1 + W, *b2 = W2 + (long)H * C;
    /* recover d from the weights is not possible; d comes from the records themselves */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], z[NF], acc1[256], s2[256];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        d = (int)k;
        if (d < 32 || d > 4096) { fprintf(stderr, "item %ld has unsupported length %u\n", i, k); return 3; }
        compute_features(xi, f, d);
        for (int j = 0; j < F; j++) {
            double s = (double)fsd[j] < 1e-6 ? 1.0 : (double)fsd[j];
            z[j] = (f[j] - (double)fmu[j]) / s;
        }
        for (int w = 0; w < W; w++) {
            double a = b1[w];
            for (int j = 0; j < F; j++) a += z[j] * W1[(long)j * W + w];
            acc1[w] = a;
        }
        const double *sc = acc1;
        if (H) {
            for (int c = 0; c < C; c++) s2[c] = b2[c];
            for (int u = 0; u < H; u++) {
                double hh = acc1[u] > 0.0 ? acc1[u] : 0.0;
                for (int c = 0; c < C; c++) s2[c] += hh * W2[(long)u * C + c];
            }
            sc = s2;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```