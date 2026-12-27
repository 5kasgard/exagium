```hypothesis
Family "feat-anoresid": a hand-crafted second-difference feature set + tiny ReLU MLP. The generator is a smooth
sinusoid quantized to bytes, so on normal windows the curvature residual r_j = x_j - (x_{j-1}+x_{j+1})/2 and the
first differences are small and stationary; a +8sd spike makes two huge |r| values, a +6sd level shift makes a
bump in |r| plus a first-half/second-half mean gap, and a frequency change raises mean |r| (top-8 mean) in one
half. 12 cheap scalars capture all three anomaly types, so a 12x8x2 MLP should classify near the feature-noise
ceiling while inference is ~40 float ops per item (hundreds of instructions), far below label-linear's 2394
ns/item cost and likely above its 0.9595 accuracy. Failure mode: if quantization noise already swamps these
statistics, dev accuracy will sit at the majority floor (~0.90) and the family should be dropped.
```
```python
"""feat-anoresid: second-difference residual features + tiny ReLU MLP for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (float32, per 64-byte window): top-3 |r|, mean |r| per half, mean of top-8 |r|, std of r, max/mean/std
of first differences, |first-half mean - second-half mean|, range, where r_j = x_j - (x_{j-1}+x_{j+1})/2.
Standardized on train, then a dense F x H x C ReLU net (Adam, lr 3e-3, L2 1e-4, batch 64).
Weights: int32 magic 0x31524641, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C] (no W2/b2 if H=0)."""
import json, math, struct, sys

import numpy as np

H = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 400000, 200
MAGIC = 0x31524641  # "AFR1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float32)
    r = X[:, 1:-1] - 0.5 * (X[:, :-2] + X[:, 2:])
    d1 = X[:, 1:] - X[:, :-1]
    a = np.abs(r)
    top = np.sort(a, axis=1)[:, ::-1]
    nr = r.shape[1]
    h = X.shape[1] // 2
    fs = [
        top[:, 0], top[:, 1], top[:, 2],
        a[:, :nr // 2].mean(1), a[:, nr - nr // 2:].mean(1),
        top[:, :min(8, nr)].mean(1),
        r.std(1),
        np.abs(d1).max(1), np.abs(d1).mean(1), d1.std(1),
        np.abs(X[:, :h].mean(1) - X[:, h:2 * h].mean(1)),
        X.max(1) - X.min(1),
    ]
    return np.stack(fs, 1).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X[:1]).shape[1]
    Zr = feats(X)
    mu = Zr.mean(0)
    sd = Zr.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    Z = ((Zr - mu) / sd).astype(np.float32)
    n = Z.shape[0]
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
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            hh = np.maximum(a, 0)
            g = sg(hh @ W2 + b2)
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
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* feat-anoresid: ./infer weights.bin in.rec N
 * Reads weights from train.py (magic 0x31524641, F, H, C; mu, sd, W1[F][H], b1[H], W2[H][C], b2[C]),
 * recomputes the 12 residual features per record exactly as in train.py, standardizes, runs the MLP,
 * writes one byte (argmax class, first max wins) per input record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 256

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

static void features(const unsigned char *xb, int d, float *f) {
    float X[MAXD], r[MAXD], a[MAXD], d1[MAXD], tmp[MAXD];
    for (int i = 0; i < d; i++) X[i] = (float)xb[i];
    int nr = d - 2, nd = d - 1, h = d / 2;
    for (int j = 0; j < nr; j++) {
        r[j] = X[j + 1] - 0.5f * (X[j] + X[j + 2]);
        a[j] = fabsf(r[j]);
    }
    for (int j = 0; j < nd; j++) d1[j] = X[j + 1] - X[j];
    float t1 = 0, t2 = 0, t3 = 0;
    for (int j = 0; j < nr; j++) {
        float v = a[j];
        if (v > t1) { t3 = t2; t2 = t1; t1 = v; }
        else if (v > t2) { t3 = t2; t2 = v; }
        else if (v > t3) t3 = v;
    }
    int n1 = nr / 2, n2 = nr - n1;
    float s1 = 0, s2 = 0;
    for (int j = 0; j < n1; j++) s1 += a[j];
    for (int j = n1; j < nr; j++) s2 += a[j];
    memcpy(tmp, a, sizeof(float) * (size_t)nr);
    int k8 = nr < 8 ? nr : 8;
    float s8 = 0;
    for (int k = 0; k < k8; k++) {
        int bi = 0;
        for (int i = 1; i < nr; i++) if (tmp[i] > tmp[bi]) bi = i;
        s8 += tmp[bi]; tmp[bi] = -1.0f;
    }
    float mr = 0;
    for (int j = 0; j < nr; j++) mr += r[j];
    mr /= (float)nr;
    float vr = 0;
    for (int j = 0; j < nr; j++) { float e = r[j] - mr; vr += e * e; }
    vr /= (float)nr;
    float ad1m = 0, ad1s = 0;
    for (int j = 0; j < nd; j++) ad1m += fabsf(d1[j]);
    ad1m /= (float)nd;
    float md1 = 0;
    for (int j = 0; j < nd; j++) md1 += d1[j];
    md1 /= (float)nd;
    for (int j = 0; j < nd; j++) { float e = d1[j] - md1; ad1s += e * e; }
    ad1s /= (float)nd;
    float mx1 = 0, ad1x = 0;
    for (int j = 0; j < nd; j++) { if (fabsf(d1[j]) > ad1x) ad1x = fabsf(d1[j]); }
    (void)mx1;
    float hm1 = 0, hm2 = 0;
    for (int j = 0; j < h; j++) hm1 += X[j];
    for (int j = h; j < 2 * h; j++) hm2 += X[j];
    hm1 /= (float)h; hm2 /= (float)h;
    float mn = X[0], mx = X[0];
    for (int i = 1; i < d; i++) { if (X[i] < mn) mn = X[i]; if (X[i] > mx) mx = X[i]; }
    f[0] = t1; f[1] = t2; f[2] = t3;
    f[3] = s1 / (float)n1; f[4] = s2 / (float)n2;
    f[5] = s8 / (float)k8; f[6] = sqrtf(vr);
    f[7] = ad1x; f[8] = ad1m; f[9] = sqrtf(ad1s);
    f[10] = fabsf(hm1 - hm2); f[11] = mx - mn;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    if (N < 0) { fprintf(stderr, "bad N\n"); return 2; }
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31524641) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || F > 256 || H < 0 || H > 1024 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long expect = 16 + 4L * (2L * F + (long)F * H + H + (H ? (long)H * C + C : (H == 0 ? 0 : 0)));
    if (H == 0) expect = 16 + 4L * (2L * F + (long)F * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1;
    const float *W2 = NULL, *b2 = NULL;
    int W = H ? H : C;
    b1 = W1 + (long)F * W;
    if (H) { W2 = b1 + H; b2 = W2 + (long)H * C; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[MAXD], acc[1024], s[256];
    unsigned char ob[1];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != F * 0 + (int)k) { /* placeholder, real check below */ }
        if ((int)k < 4 || (int)k > MAXD) { fprintf(stderr, "item %ld has %u bytes\n", i, k); return 3; }
        features(xi, (int)k, f);
        for (int w = 0; w < (H ? H : C); w++) acc[w] = b1[w];
        for (int j = 0; j < F; j++) {
            float z = (f[j] - mu[j]) / sd[j];
            if (H) {
                const float *row = W1 + (long)j * H;
                for (int w = 0; w < H; w++) acc[w] += z * row[w];
            } else {
                const float *row = W1 + (long)j * C;
                for (int c = 0; c < C; c++) acc[c] += z * row[c];
            }
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float hh = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += hh * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        ob[0] = best;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```