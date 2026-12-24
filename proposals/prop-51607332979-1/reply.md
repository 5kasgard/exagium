```hypothesis
Family: label-shapefeat — a fixed, hand-designed set of window-shape features (level shift between halves,
max first/second difference for spikes, lag-1/lag-2 autocorrelation and mean |diff| for frequency changes,
outlier count, range) standardized by training statistics, fed to a small ReLU MLP trained with Adam in numpy.
The anomaly types in the card are exactly captured by these statistics: a +−8 sd spike dominates diff features,
a +6 sd shift dominates the half-mean feature, and a frequency change flattens lag-1 autocorrelation of the
otherwise smooth noisy sinusoid. Unlike label-linear (which must learn per-byte lookup tables from scratch),
this family injects the right inductive bias, so it should reach higher dev accuracy with far fewer parameters.
Cost per item is ~15 float passes over 64 bytes — cheaper than a 64x256 table lookup MLP. A result showing the
negative: dev accuracy at or below label-linear's (i.e., the feature map misses the anomaly structure), or
non-deterministic weights across two training runs.
```
```python
"""label-shapefeat: fixed shape features + small ReLU MLP for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per d-byte window (raw byte values, monotone transform is enough): half-mean shift, edge shift,
max |d1|, max |d2|, mean |d1|, std, range, lag-1 autocorr, lag-2 autocorr, outlier count (|z|>3.5).
Features are z-scored with training stats, then H=8 hidden ReLU units, softmax, Adam lr 3e-3, L2 1e-4,
minibatch 64, epochs min(200, ceil(600000/n)).
weights.bin: int32 magic 0x53485031, nf, H, C; float32 mu[nf], inv_sd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 200
MAGIC = 0x53485031


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, d) uint8 -> float feature matrix (n, 10), all computed deterministically
    x = X.astype(np.float64)
    n, d = x.shape
    m = x.mean(axis=1)
    s = x.std(axis=1) + 1e-9
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    half = x[:, d // 2:].mean(axis=1) - x[:, :d // 2].mean(axis=1)
    edge = x[:, -d // 4:].mean(axis=1) - x[:, :d // 4].mean(axis=1)
    zc = (x - m[:, None]) / s[:, None]
    v = (zc * zc).sum(axis=1) + 1e-12
    a1 = (zc[:, :-1] * zc[:, 1:]).sum(axis=1) / v
    a2 = (zc[:, :-2] * zc[:, 2:]).sum(axis=1) / v
    outliers = (np.abs(zc) > 3.5).sum(axis=1).astype(np.float64)
    return np.stack([half, edge, np.abs(d1).max(axis=1), np.abs(d2).max(axis=1),
                     np.abs(d1).mean(axis=1), x.std(axis=1), x.max(axis=1) - x.min(axis=1),
                     a1, a2, outliers], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    nf = F.shape[1]
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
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
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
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
                mm, vv = state[i]
                mm *= 0.9; mm += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, nf, H, C)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-shapefeat: ./infer weights.bin in.rec N
 * Recomputes the 10 shape features per 64-byte (any d >= 4) window in double, z-scores them with stored
 * stats, runs the H-unit ReLU MLP, writes one byte per record: the argmax class (first max wins).
 * Format (see train.py): int32 magic 0x53485031, nf, H, C; float32 mu[nf], inv_sd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 16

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
    if (nw < 16 || hd[0] != 0x53485031) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], H = hd[2], C = hd[3];
    if (nf < 1 || nf > MAXF || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *invsd = mu + nf;
    const float *W1 = invsd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * nf);
    double *hid = malloc(sizeof(double) * H);
    double *sc = malloc(sizeof(double) * C);
    unsigned char ob[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 4) { fprintf(stderr, "item %ld too short (%u)\n", i, k); return 3; }
        int d = (int)k;
        double m = 0, m2 = 0;
        for (int j = 0; j < d; j++) { m += xi[j]; m2 += (double)xi[j] * xi[j]; }
        m /= d; double var = m2 / d - m * m; double sd = sqrt(var > 0 ? var : 0) + 1e-9;
        double half = 0, edge = 0, mad1 = 0, maxa1 = 0, maxa2 = 0;
        for (int j = d / 2; j < d; j++) half += xi[j];
        for (int j = 0; j < d / 2; j++) edge += xi[j];
        half = half / (d - d / 2) - edge / (d / 2);
        double e4 = 0, h4 = 0;
        for (int j = d - d / 4; j < d; j++) e4 += xi[j];
        for (int j = 0; j < d / 4; j++) h4 += xi[j];
        edge = e4 / (d / 4) - h4 / (d / 4);
        for (int j = 1; j < d; j++) {
            double a = fabs((double)xi[j] - xi[j - 1]);
            mad1 += a; if (a > maxa1) maxa1 = a;
        }
        mad1 /= (d - 1);
        for (int j = 1; j + 1 < d; j++) {
            double a = fabs((double)xi[j + 1] - 2.0 * xi[j] + xi[j - 1]);
            if (a > maxa2) maxa2 = a;
        }
        double v = 0, a1 = 0, a2 = 0, out_n = 0, mx = 0, mn = 255;
        for (int j = 0; j < d; j++) {
            double z = ((double)xi[j] - m) / sd;
            v += z * z;
            if (j + 1 < d) a1 += z * (((double)xi[j + 1] - m) / sd);
            if (j + 2 < d) a2 += z * (((double)xi[j + 2] - m) / sd);
            if (fabs(z) > 3.5) out_n += 1;
            if (xi[j] > mx) mx = xi[j];
            if (xi[j] < mn) mn = xi[j];
        }
        v += 1e-12;
        double F[MAXF];
        F[0] = half; F[1] = edge; F[2] = maxa1; F[3] = maxa2; F[4] = mad1;
        F[5] = sd; F[6] = mx - mn; F[7] = a1 / v; F[8] = a2 / v; F[9] = out_n;
        for (int f = 0; f < nf; f++) fv[f] = (F[f] - (double)mu[f]) * (double)invsd[f];
        double hmax = -1e30;
        for (int u = 0; u < H; u++) {
            double a = (double)b1[u];
            for (int f = 0; f < nf; f++) a += fv[f] * (double)W1[(long)f * H + u];
            hid[u] = a > 0 ? a : 0;
            if (hid[u] > hmax) hmax = hid[u];
        }
        (void)hmax;
        int best = 0;
        for (int c = 0; c < C; c++) {
            double a = (double)b2[c];
            for (int u = 0; u < H; u++) a += hid[u] * (double)W2[(long)u * C + c];
            sc[c] = a;
            if (c > 0 && a > sc[best]) best = c;
        }
        ob[0] = (unsigned char)best;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```