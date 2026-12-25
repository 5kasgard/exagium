```hypothesis
Family: label-featmlp — a small handcrafted-feature MLP for anomaly windows. Instead of learning from raw bytes, extract six interpretable statistics per 64-sample window (max |second difference|, half-mean shift, mean squared second difference, roughness, max CUSUM shift, max 16-sample second-diff energy), z-score them on training stats, and train a tiny 16-unit ReLU MLP with a class-weighted softmax (10% positives). These features directly match the three injection types: spikes dominate f1/f3, level shifts dominate f2/f5, frequency changes dominate f3/f4/f6, so a linear/ReLU boundary on them should beat a per-byte linear table, which must synthesize these from 64 summed lookups. Inference is O(1) per item (6 features + 16 hidden units), far cheaper than a 64x256 table lookup. Failure mode: if injections are not separable by these statistics (e.g. subtle frequency changes indistinguishable in second-difference energy), dev accuracy will fall to or below the label-linear baseline.
```

```python
"""label-featmlp: handcrafted anomaly statistics + small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte window (per-record mean removed):
  f1 max|second difference|            (spike)
  f2 mean(last32) - mean(first32)      (level shift)
  f3 mean(second difference squared)   (spike / frequency change)
  f4 mean(first difference squared)    (roughness / frequency change)
  f5 max|cumulative mean deviation|    (level shift anywhere)
  f6 max sum of squared 2nd diffs over 15-lag window (local frequency burst)
z-scored with training mean/sd; MLP H=16 ReLU, softmax, Adam, class-weighted.
Weights file: int32 magic 0x46414D31, F, H, C; then float64 mu[F], sd[F],
W1[H][F] (row-major), b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46414D31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64)
    u = x - x.mean(1, keepdims=True)
    d1 = u[:, 1:] - u[:, :-1]
    d2 = u[:, 2:] - 2.0 * u[:, 1:-1] + u[:, :-2]
    f1 = np.abs(d2).max(1)
    f2 = x[:, 32:].mean(1) - x[:, :32].mean(1)
    f3 = (d2 * d2).mean(1)
    f4 = (d1 * d1).mean(1)
    c = np.cumsum(u, axis=1) / np.arange(1, x.shape[1] + 1)
    f5 = np.abs(c).max(1)
    s2 = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(d2 * d2, axis=1)], axis=1)
    w = 15
    f6 = (s2[:, w:] - s2[:, :-w]).max(1)
    return np.stack([f1, f2, f3, f4, f5, f6], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X).shape[1]
    Z = features(X)
    mu, sd = Z.mean(0), Z.std(0)
    sd[sd == 0] = 1.0
    Z = ((Z - mu) / sd).astype(np.float64)
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    npos = max(1, int((y == 1).sum()))
    sw = np.where(y == 1, (n - npos) / npos, 1.0)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], sw[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return P * ww[:, None] / ww.sum()

            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh / len(idx) + L2 * W1, gh.sum(0) / len(idx),
                     h.T @ g / len(idx) + L2 * W2, g.sum(0) / len(idx)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W1.astype("<f8").tobytes() + b1.astype("<f8").tobytes()
    out += W2.astype("<f8").tobytes() + b2.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featmlp: ./infer weights.bin in.rec N
 * Recomputes the six anomaly statistics per 64-byte window, z-scores them,
 * runs the ReLU MLP, writes the argmax class (first max wins) as one byte.
 * Weights file: int32 magic 0x46414D31, F, H, C; float64 mu[F], sd[F],
 * W1[H][F], b1[H], W2[H][C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x46414D31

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
    if (nw < 16 || memcmp(wb, &(int32_t){MAGIC}, 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F, H, C;
    memcpy(&F, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (F < 1 || H < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long want = 16 + 8L * (2L * F + (long)H * F + H + (long)H * C + C);
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + F;
    const double *W1 = sd + F;
    const double *b1 = W1 + (long)H * F;
    const double *W2 = b1 + H;
    const double *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *z = malloc(sizeof(double) * F);
    double *h = malloc(sizeof(double) * H);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double u[64], mean = 0.0;
        for (int t = 0; t < 64; t++) { u[t] = (double)xi[t]; mean += u[t]; }
        mean /= 64.0;
        for (int t = 0; t < 64; t++) u[t] -= mean;
        double f1 = 0.0, f3 = 0.0, f4 = 0.0, f5 = 0.0, f6 = 0.0;
        double f2 = 0.0;
        for (int t = 32; t < 64; t++) f2 += xi[t];
        for (int t = 0; t < 32; t++) f2 -= xi[t];
        f2 /= 32.0;
        for (int t = 1; t < 64; t++) { double dd = u[t] - u[t - 1]; f4 += dd * dd; }
        f4 /= 63.0;
        for (int t = 1; t < 63; t++) {
            double dd = u[t + 1] - 2.0 * u[t] + u[t - 1];
            double ad = dd < 0 ? -dd : dd;
            if (ad > f1) f1 = ad;
            f3 += dd * dd;
        }
        f3 /= 62.0;
        double cs = 0.0;
        for (int t = 0; t < 64; t++) {
            cs += u[t];
            double v = cs / (double)(t + 1);
            if (v < 0) v = -v;
            if (v > f5) f5 = v;
        }
        double run = 0.0; int wl = 15;
        for (int t = 0; t < 62; t++) {
            double dd = u[t + 2] - 2.0 * u[t + 1] + u[t];
            run += dd * dd;
            if (t >= wl) { dd = u[t - wl + 2] - 2.0 * u[t - wl + 1] + u[t - wl]; run -= dd * dd; }
            if (t >= wl - 1 && run > f6) f6 = run;
        }
        const double fv[6] = {f1, f2, f3, f4, f5, f6};
        for (int j = 0; j < F; j++) z[j] = (fv[j] - mu[j]) / sd[j];
        for (int a = 0; a < H; a++) {
            double v = b1[a];
            for (int j = 0; j < F; j++) v += z[j] * W1[(long)a * F + j];
            h[a] = v > 0.0 ? v : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double v = b2[c];
            for (int a = 0; a < H; a++) v += h[a] * W2[(long)a * C + c];
            s[c] = v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```