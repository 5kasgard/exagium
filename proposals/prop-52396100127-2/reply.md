```hypothesis
Family: label-spec — hand-crafted signal features + small ReLU net (not in the existing list; anofeat/sigfeat are different feature sets and both reached 0.9815).
The anomalies are generative: spike (huge |first/second difference|), level shift (first-half vs second-half mean), frequency change (shifted DFT spectrum). 16 cheap features — mean, std, min, max, MAD, level diff, max|Δ1|, max|Δ2|, DFT magnitudes k=1..8 (Goertzel dot products against a stored cos/sin table, no libm trig at infer time) — capture all three mechanisms directly, so a tiny H=8 net should reach ~0.98 while staying near the feature-model cost front (~3–5k instructions/item, cheaper than featlog 4433).
Falsified if dev accuracy ≤ 0.9705 (label-linear) or cost exceeds ~10k instructions/item: then the fixed features miss the anomaly modes.
```

```python
"""label-spec: 16 hand-crafted signal features + H=8 ReLU net for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights: int32 magic 0x31435053, d, F, H, C; float64 cost[D*FREQ], sint[D*FREQ], mu[F], sd[F],
W1[F*H], b1[H], W2[H*C], b2[C]. infer.c recomputes the same features in double."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 8, 3e-3, 1e-4, 64, 600000, 150
D, FREQ = 64, 8
MAGIC = 0x31435053  # "SPC1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    """X: (n, 64) uint8. Returns (n, F) float64 features plus the DFT tables."""
    S = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    mean = S.mean(axis=1)
    feats = [
        mean,
        S.std(axis=1),
        S.min(axis=1),
        S.max(axis=1),
        np.abs(S - mean[:, None]).mean(axis=1),
        S[:, 32:].mean(axis=1) - S[:, :32].mean(axis=1),
        np.abs(np.diff(S, axis=1)).max(axis=1),
        np.abs(S[:, 2:] - 2.0 * S[:, 1:-1] + S[:, :-2]).max(axis=1),
    ]
    th = np.arange(FREQ)[:, None] * (2.0 * math.pi * np.arange(D)[None, :] / D)
    tab_c = np.cos(th).astype(np.float32).astype(np.float64)
    tab_s = np.sin(th).astype(np.float32).astype(np.float64)
    for k in range(FREQ):
        c = (S * tab_c[k]).sum(axis=1) / D
        s = (S * tab_s[k]).sum(axis=1) / D
        feats.append(np.hypot(c, s))
    return np.stack(feats, axis=1), tab_c, tab_s


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F, n = 8 + FREQ, X.shape[0]
    Z, tab_c, tab_s = features(X)
    mu, sd = Z.mean(axis=0), Z.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = (Z - mu) / sd

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0.0)
            s = h @ W2 + b2
            s = s - s.max(axis=1, keepdims=True)
            P = np.exp(s)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy))
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(axis=0), h.T @ g + L2 * W2, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", MAGIC, D, F, H) + struct.pack("<i", C)
    out += tab_c.astype("<f8").tobytes() + tab_s.astype("<f8").tobytes()
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W1.astype("<f8").tobytes() + b1.astype("<f8").tobytes()
    out += W2.astype("<f8").tobytes() + b2.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-spec: ./infer weights.bin in.rec N
 * Recomputes the 16 signal features (same formulas as train.py, double precision),
 * z-scores them, runs the H-unit ReLU net, outputs the argmax class byte per item.
 * Weights layout (see train.py): int32 magic,d,F,H,C; f64 cost[D*F], sint[D*F],
 * mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define FREQ 8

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

static double getd(const unsigned char *b, long off) {
    double v; memcpy(&v, b + off, 8); return v;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    int32_t magic, d32, F, H, C;
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, w, 4); memcpy(&d32, w + 4, 4); memcpy(&F, w + 8, 4);
    memcpy(&H, w + 12, 4); memcpy(&C, w + 16, 4);
    long need = 20 + 8L * (2L * FREQ * D + 2L * F + (long)F * H + H + (long)H * C + C);
    if (magic != 0x31435053 || d32 != D || F != 8 + FREQ || H < 1 || C < 1 || C > 256 || nw != need) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *p = w + 20;
    long off = 0;
    const unsigned char *tab_c = p + off; off += 8L * FREQ * D;
    const unsigned char *tab_s = p + off; off += 8L * FREQ * D;
    const unsigned char *mu_b = p + off;  off += 8L * F;
    const unsigned char *sd_b = p + off;  off += 8L * F;
    const unsigned char *W1_b = p + off;  off += 8L * F * H;
    const unsigned char *b1_b = p + off;  off += 8L * H;
    const unsigned char *W2_b = p + off;  off += 8L * (long)H * C;
    const unsigned char *b2_b = p + off;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double s[D], f[8 + FREQ], hid[256], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int j = 0; j < D; j++) s[j] = (double)xi[j] / 255.0 * 8.0 - 4.0;
        double mean = 0.0;
        for (int j = 0; j < D; j++) mean += s[j];
        mean /= D;
        double var = 0.0, mn = s[0], mx = s[0], mad = 0.0;
        for (int j = 0; j < D; j++) {
            double d0 = s[j] - mean;
            var += d0 * d0;
            mad += fabs(d0);
            if (s[j] < mn) mn = s[j];
            if (s[j] > mx) mx = s[j];
        }
        var /= D; mad /= D;
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < 32; j++) { m1 += s[j]; m2 += s[j + 32]; }
        double maxd1 = 0.0, maxd2 = 0.0;
        for (int j = 0; j + 1 < D; j++) {
            double a1 = fabs(s[j + 1] - s[j]);
            if (a1 > maxd1) maxd1 = a1;
        }
        for (int j = 0; j + 2 < D; j++) {
            double a2 = fabs(s[j + 2] - 2.0 * s[j + 1] + s[j]);
            if (a2 > maxd2) maxd2 = a2;
        }
        f[0] = mean; f[1] = sqrt(var); f[2] = mn; f[3] = mx; f[4] = mad;
        f[5] = m2 / 32.0 - m1 / 32.0; f[6] = maxd1; f[7] = maxd2;
        for (int kk = 0; kk < FREQ; kk++) {
            double cr = 0.0, ci = 0.0;
            const unsigned char *crow = tab_c + 8L * kk * D;
            const unsigned char *srow = tab_s + 8L * kk * D;
            for (int j = 0; j < D; j++) {
                cr += s[j] * getd(crow, 8L * j);
                ci += s[j] * getd(srow, 8L * j);
            }
            cr /= D; ci /= D;
            f[8 + kk] = sqrt(cr * cr + ci * ci);
        }
        for (int j = 0; j < F; j++) f[j] = (f[j] - getd(mu_b, 8L * j)) / getd(sd_b, 8L * j);
        for (int u = 0; u < H; u++) {
            double a = getd(b1_b, 8L * u);
            for (int j = 0; j < F; j++) a += f[j] * getd(W1_b, 8L * ((long)j * H + u));
            hid[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double a = getd(b2_b, 8L * c);
            for (int u = 0; u < H; u++) a += hid[u] * getd(W2_b, 8L * ((long)u * C + c));
            sc[c] = a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fputc(best, stdout);
    }
    return 0;
}
```