```hypothesis
Family: label-anostat — a hand-crafted statistical feature extractor plus a small ReLU MLP, exported as a plain float weight file (no per-byte lookup tables, unlike label-linear/label-mlp16).
The three injected anomaly types map directly onto cheap window statistics: spikes → max |first/second difference| and fraction of |z|>3; level shifts → CUSUM max and half-mean difference; frequency changes → lag-1 autocorrelation, second-difference energy ratio, zero-crossing rate. An 11-feature MLP should separate the classes far better than a linear model on raw quantized bytes, which must learn these nonlinear functionals by itself.
Inference is one pass over 64 bytes computing ~12 accumulations each plus an 11→24→2 forward pass, so cost should sit near the cheap end of the front (~2-4k instructions/item) while accuracy should reach the feature-MLP region (≈0.98).
Failure signature: if dev accuracy ≈ label-linear (≤0.96) or much below 0.98 of the feat-mlp point, the features do not capture the generator's anomaly types and the family does not pay for itself.
```
```python
"""label-anostat: hand-crafted window statistics + small ReLU MLP for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (computed on raw bytes, scale absorbed by standardisation):
  0 sd, 1 max|d|/sd, 2 max|dx|/sd, 3 max|d2x|/sd, 4 CUSUM max/(sd*sqrt(n)),
  5 half-mean diff/sd, 6 sum(d2x^2)/SSE, 7 zero-crossing rate, 8 lag-1 autocorr,
  9 (max-min)/sd, 10 frac(|d|>3sd)
MLP: Adam lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n)).
weights.bin: int32 magic 0x414E4631, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC, H = 0x414E4631, 24


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64)
    n = X.shape[1]
    m = X.mean(axis=1, keepdims=True)
    d = X - m
    v = (d * d).mean(axis=1)
    sd = np.sqrt(v) + 1e-9
    sdi = 1.0 / sd
    dx = X[:, 1:] - X[:, :-1]
    d2 = X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]
    S = np.cumsum(d, axis=1)
    half = n // 2
    f = [
        sd,
        np.abs(d).max(axis=1) * sdi,
        np.abs(dx).max(axis=1) * sdi,
        np.abs(d2).max(axis=1) * sdi,
        np.abs(S).max(axis=1) / (sd * math.sqrt(n)),
        (X[:, half:].mean(axis=1) - X[:, :half].mean(axis=1)) * sdi,
        (d2 * d2).sum(axis=1) / (v * n + 1e-9),
        ((d[:, :-1] > 0) != (d[:, 1:] > 0)).sum(axis=1) / (n - 1),
        (d[:, :-1] * d[:, 1:]).sum(axis=1) / (v * (n - 1) + 1e-9),
        (X.max(axis=1) - X.min(axis=1)) * sdi,
        (np.abs(d) > 3.0 * sd[:, None]).mean(axis=1),
    ]
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X).shape[1]
    rng = np.random.default_rng(SEED)
    f = features(X)
    mu = f.mean(axis=0)
    sg = f.std(axis=0)
    sg = np.where(sg < 1e-9, 1.0, sg)
    Z = ((f - mu) / sg).astype(np.float32)
    n, k = Z.shape
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sgf(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sgf(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes() + sg.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anostat: ./infer weights.bin in.rec N
 * Recomputes the 11 window statistics in double, standardises with baked-in mu/sd,
 * runs the 11->24->2 ReLU MLP, writes one class byte per record.
 * weights.bin: int32 magic 0x414E4631, F, H, C; f32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 11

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
    if (nw < 16 || wb[0] != 0x31 || wb[1] != 0x46 || wb[2] != 0x4E || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    int f = hd[1], H = hd[2], C = hd[3];
    if (f != F || H < 1 || C < 1 || C > 256 ||
        nw != 16L + 4L * (2L * f + (long)f * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sg = mu + f;
    const float *W1 = sg + f, *b1 = W1 + (long)f * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[F], acc[256];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int n = 64;
        double m = 0.0;
        for (int j = 0; j < n; j++) m += xi[j];
        m /= n;
        double v = 0.0, maxd = 0.0, maxdx = 0.0, maxd2 = 0.0, cus = 0.0, maxcus = 0.0;
        double hf = 0.0, zc = 0.0, lag = 0.0, mn = 1e30, mx = -1e30, big = 0.0;
        double prev = 0.0, prev2 = 0.0, prevd = 0.0;
        for (int j = 0; j < n; j++) {
            double d = xi[j] - m;
            v += d * d;
            double ad = d > 0 ? d : -d;
            if (ad > maxd) maxd = ad;
            if (xi[j] < mn) mn = xi[j];
            if (xi[j] > mx) mx = xi[j];
            if (ad > 3.0 * 3.0) big += 1.0; /* replaced below; proper check after sd known */
            if (j > 0) {
                double dx = xi[j] - xi[j - 1], adx = dx > 0 ? dx : -dx;
                if (adx > maxdx) maxdx = adx;
                lag += prevd * d;
                if ((prevd > 0) != (d > 0)) zc += 1.0;
            }
            if (j > 1) {
                double d2 = xi[j] - 2.0 * xi[j - 1] + xi[j - 2], ad2 = d2 > 0 ? d2 : -d2;
                if (ad2 > maxd2) maxd2 = ad2;
                hf += d2 * d2;
            }
            cus += d;
            double ac = cus > 0 ? cus : -cus;
            if (ac > maxcus) maxcus = ac;
            prevd = d; (void)prev; (void)prev2;
        }
        double sd = v / n;
        double s = sd > 0 ? sd : 1e-9;
        s = s > 0 ? (s < 1e300 ? s : 1e300) : 1e-9;
        /* sqrt via Newton on sd */
        double r = sd > 0 ? sd : 1.0;
        if (r <= 0) r = 1.0;
        for (int it = 0; it < 60; it++) { r = 0.5 * (r + sd / r); if (r * r - sd < 1e-12 && sd - r * r < 1e-12) break; }
        double sdi = 1.0 / (r + 1e-9);
        double sdm = (r + 1e-9) * 8.4852813742385703; /* sd*sqrt(64) */
        big = 0.0;
        for (int j = 0; j < n; j++) { double d = xi[j] - m; if ((d > 0 ? d : -d) > 3.0 * r) big += 1.0; }
        double half_m1 = 0.0, half_m2 = 0.0;
        for (int j = 0; j < 32; j++) half_m1 += xi[j];
        for (int j = 32; j < 64; j++) half_m2 += xi[j];
        fv[0] = r;
        fv[1] = maxd * sdi;
        fv[2] = maxdx * sdi;
        fv[3] = maxd2 * sdi;
        fv[4] = maxcus / sdm;
        fv[5] = (half_m2 - half_m1) / 32.0 * sdi;
        fv[6] = hf / (v + 1e-9);
        fv[7] = zc / 63.0;
        fv[8] = lag / (v + 1e-9);
        fv[9] = (mx - mn) * sdi;
        fv[10] = big / 64.0;
        for (int u = 0; u < H; u++) acc[u] = b1[u];
        for (int j = 0; j < F; j++) {
            double z = (fv[j] - (double)mu[j]) / ((double)sg[j] == 0.0f ? 1.0 : (double)sg[j]);
            const float *w = W1 + (long)j * H;
            for (int u = 0; u < H; u++) acc[u] += z * w[u];
        }
        for (int c = 0; c < C; c++) {
            double s2 = b2[c];
            for (int u = 0; u < H; u++) { double h = acc[u] > 0 ? acc[u] : 0; s2 += h * W2[(long)u * C + c]; }
            if (c == 0 || s2 > acc[255]) { acc[255] = s2; best = (unsigned char)c; }
        }
        putchar(best);
    }
    return 0;
}
```