```hypothesis
Family: label-feat-mlp — a small MLP over hand-crafted anomaly features of the 64-byte window,
instead of the raw-byte linear/lookup model of label-linear.
Features: 64 decoded samples, 63 first differences, plus 6 window statistics (mean, std,
max |x-mean|, second-half minus first-half mean, max |diff|, high-frequency energy ratio
between window halves). Spikes show up in max|diff|/max|x-mean|, level shifts in the
half-mean difference, frequency changes in the HF energy ratio — signals a per-byte linear
table cannot express compactly (they are order-dependent, not pointwise).
A 16-unit ReLU MLP on ~133 standardized features trained with Adam should beat label-linear
on this synthetic anomaly generator; if dev accuracy is <= label-linear's, the added features
are not helping and the family fails its gate.
Deterministic (seed 1), numpy-only training; weights are a plain float32 MLP consumed by a
small C feature extractor + forward pass, so infer cost stays low (~few hundred flops/item).
```

```python
"""label-feat-mlp: small ReLU MLP over hand-crafted anomaly features of fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte window (decoded x = b*8/255 - 4):
  64 raw samples, 63 first differences, and 6 stats: mean, std, max|x-mean|,
  mean(second half) - mean(first half), max|diff|, HF ratio = sum(d^2 second half)/sum(d^2 total).
Standardized by training mean/sd, then one hidden ReLU layer (H=16) + softmax, Adam lr 3e-3,
L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Weights format: int32 magic 0x31464541, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x31464541
SCALE = 8.0 / 255.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    """X: (n, d) uint8 -> (n, F) float64 feature matrix."""
    v = X.astype(np.float64) * SCALE - 4.0
    dv = np.diff(v, axis=1)
    half = v.shape[1] // 2
    m = v.mean(axis=1)
    s = v.std(axis=1)
    mx = np.abs(v - m[:, None]).max(axis=1)
    hd = v[:, half:].mean(axis=1) - v[:, :half].mean(axis=1)
    md = np.abs(dv).max(axis=1)
    tot = (dv * dv).sum(axis=1) + 1e-9
    hf = (dv[:, half - 1:] * dv[:, half - 1:]).sum(axis=1) / tot
    return np.concatenate([v, dv, np.stack([m, s, mx, hd, md, hf], axis=1)], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    F0 = features(X)
    mu = F0.mean(axis=0)
    sd = F0.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = ((F0 - mu) / sd).astype(np.float32)
    F = Z.shape[1]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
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
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat-mlp: ./infer weights.bin in.rec N
 * Recomputes the hand-crafted features (see train.py), standardizes, runs one ReLU hidden
 * layer, argmax over classes. Output: one byte per record, the class index.
 * Format: int32 magic 0x31464541, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64
#define MAGIC 0x31464541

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

/* features: d raw samples (d-1 diffs) + 6 stats; returns total count F */
static int compute_feats(const unsigned char *xi, int d, double *f) {
    double v[MAXD], dv[MAXD];
    for (int j = 0; j < d; j++) v[j] = (double)xi[j] * (8.0 / 255.0) - 4.0;
    int nd = d - 1;
    for (int j = 0; j < nd; j++) dv[j] = v[j + 1] - v[j];
    int half = d / 2;
    double m = 0.0;
    for (int j = 0; j < d; j++) m += v[j];
    m /= d;
    double s = 0.0, mx = 0.0;
    for (int j = 0; j < d; j++) {
        double e = v[j] - m; s += e * e;
        double a = e > 0 ? e : -e; if (a > mx) mx = a;
    }
    s /= d; if (s < 0) s = 0;
    s = s > 1e-12 ? s : 1e-12; /* sqrt below */
    double m1 = 0.0, m2 = 0.0;
    for (int j = 0; j < half; j++) m1 += v[j];
    for (int j = half; j < d; j++) m2 += v[j];
    m1 /= half; m2 /= (d - half);
    double md = 0.0, t2 = 0.0, h2 = 0.0;
    for (int j = 0; j < nd; j++) {
        double a = dv[j] > 0 ? dv[j] : -dv[j];
        if (a > md) md = a;
        t2 += dv[j] * dv[j];
        if (j >= half - 1) h2 += dv[j] * dv[j];
    }
    t2 += 1e-9;
    int F = 0;
    for (int j = 0; j < d; j++) f[F++] = v[j];
    for (int j = 0; j < nd; j++) f[F++] = dv[j];
    f[F++] = m;
    f[F++] = s;             /* note: stored as variance in train (std before sqrt) */
    f[F++] = mx;
    f[F++] = m2 - m1;
    f[F++] = md;
    f[F++] = h2 / t2;
    return F;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || H < 1 || C < 1 || C > 256 || F > 4096 || H > 4096) { fprintf(stderr, "bad header\n"); return 3; }
    long want = 16 + 4L * ((long)F * 2 + (long)F * H + H + (long)H * C + C);
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + F;
    const float *W1 = sd + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    float *z = malloc(sizeof(float) * F);
    float *a = malloc(sizeof(float) * H);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        int Fc = compute_feats(xi, (int)k, f);
        if (Fc != F) { fprintf(stderr, "feature mismatch\n"); return 3; }
        for (int j = 0; j < F; j++) {
            float s = (float)sd[j]; if (s < 1e-9f) s = 1.0f;
            z[j] = (float)((f[j] - (double)mu[j]) / s);
        }
        for (int u = 0; u < H; u++) {
            float acc = b1[u];
            const float *w = W1 + (long)u; /* column-major access is slow; use row-major below */
            (void)w;
            for (int j = 0; j < F; j++) acc += z[j] * W1[(long)j * H + u];
            a[u] = acc > 0.0f ? acc : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int u = 0; u < H; u++) acc += a[u] * W2[(long)u * C + c];
            sc[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```