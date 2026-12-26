```hypothesis
Family "anofeat-mlp": hand-crafted anomaly features (median-filter residual stats, first/second difference
extremes, sliding level-shift across splits 16/32/48, half-window std ratio and mean-|diff| shift, zero-
crossing counts total and per half, moving-average deviation) fed to a small ReLU MLP (18 -> 24 -> 2),
trained with Adam in numpy and exported as plain float32 weights.
Why: the three injected anomaly types (spike, level shift, frequency change) each map directly onto a few of
these features, so a tiny model on 18 informative scalars should beat raw-byte linear tables (0.9595) and
rival raw-byte MLPs while computing only ~600 flops/item instead of scanning 64x256 tables.
Risk: if frequency changes are not captured by zero-crossing/statistical features, accuracy plateaus near
the anofeat family (0.978); if dev accuracy does not clear 0.96 at well under label-linear's cost, the
family does not work.
```

```python
"""anofeat-mlp: hand-crafted anomaly features + small ReLU MLP for the 64-byte anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights: int32 magic 0x41464D31, nf, H, C; float32 mu[nf], sd[nf], W1[nf*H], b1[H], W2[H*C], b2[C].
Feature order (must match infer.c): 0 mean, 1 std, 2 max|med-res|, 3 mean|med-res|, 4 std med-res,
5 max|d1|, 6 mean|d1|, 7 std d1, 8 max|d2|, 9 mean|d2|, 10 max split-shift, 11 shift@32,
12 mean|d1| right - left half, 13 std right/(std left+eps), 14 zc total, 15 |zc1-zc2|,
16 max|movavg8-res|, 17 mean|movavg8-res|."""
import json, math, struct, sys

import numpy as np

NF, H = 18, 24
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x41464D31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    x = X.astype(np.float32) - np.float32(127.5)
    mean = x.mean(axis=1)
    f = [mean, x.std(axis=1)]
    # median filter width 5, clamped edges
    idx = np.clip(np.arange(d)[:, None] + np.arange(-2, 3)[None, :], 0, d - 1)
    med = np.median(x[:, idx], axis=2)
    r = x - med
    f += [np.abs(r).max(axis=1), np.abs(r).mean(axis=1), r.std(axis=1)]
    d1 = np.diff(x, axis=1)
    f += [np.abs(d1).max(axis=1), np.abs(d1).mean(axis=1), d1.std(axis=1)]
    d2 = np.diff(x, 2, axis=1)
    f += [np.abs(d2).max(axis=1), np.abs(d2).mean(axis=1)]
    shifts = [np.abs(x[:, s:].mean(axis=1) - x[:, :s].mean(axis=1)) for s in (16, 32, 48)]
    f += [np.maximum(np.maximum(shifts[0], shifts[1]), shifts[2]), shifts[1]]
    f += [np.abs(d1[:, 31:]).mean(axis=1) - np.abs(d1[:, :31]).mean(axis=1)]
    f += [x[:, 32:].std(axis=1) / (x[:, :32].std(axis=1) + 1e-6)]
    sgn = x >= mean[:, None]
    tr = sgn[:, :-1] != sgn[:, 1:]
    zc = tr.sum(axis=1)
    zc1 = tr[:, :31].sum(axis=1)
    f += [zc.astype(np.float32), np.abs(zc - 2 * zc1).astype(np.float32)]
    idx8 = np.clip(np.arange(d)[:, None] + np.arange(-3, 5)[None, :], 0, d - 1)
    e = x - x[:, idx8].mean(axis=2)
    f += [np.abs(e).max(axis=1), np.abs(e).mean(axis=1)]
    return np.stack(f, axis=1).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    nf = F.shape[1]
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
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

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anofeat-mlp inference: ./infer weights.bin in.rec N
 * Recomputes the 18 anomaly features per 64-byte record (same order/formulas as train.py),
 * runs the 18->24->2 ReLU MLP, writes one byte (argmax class, first max wins) per record. */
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

static float fabsf_(float v) { return v < 0.0f ? -v : v; }

static float median5(float *v) { /* insertion sort of 5, return middle */
    for (int i = 1; i < 5; i++) { float key = v[i]; int j = i - 1;
        while (j >= 0 && v[j] > key) { v[j + 1] = v[j]; j--; } v[j + 1] = key; }
    return v[2];
}

#define D 64
#define NF 18

static void feat(const unsigned char *b, float *f) {
    float x[D];
    for (int i = 0; i < D; i++) x[i] = (float)b[i] - 127.5f;
    double sm = 0.0;
    for (int i = 0; i < D; i++) sm += x[i];
    float mn = (float)(sm / D), sq = 0.0f;
    for (int i = 0; i < D; i++) { float t = x[i] - mn; sq += t * t; }
    f[0] = mn; f[1] = sqrtf(sq / D);
    float med[D];
    for (int i = 0; i < D; i++) {
        float w[5];
        for (int o = 0; o < 5; o++) { int j = i + o - 2; j = j < 0 ? 0 : (j > 63 ? 63 : j); w[o] = x[j]; }
        med[i] = median5(w);
    }
    float mr = 0.0f, ar = 0.0f, sr = 0.0f;
    for (int i = 0; i < D; i++) { float t = fabsf_(x[i] - med[i]); if (t > mr) mr = t; ar += t; sr += t * t; }
    f[2] = mr; f[3] = ar / D; f[4] = sqrtf(sr / D - f[3] * f[3]);
    float d1[D - 1], m1 = 0.0f, a1 = 0.0f, s1 = 0.0f;
    for (int i = 0; i < D - 1; i++) {
        d1[i] = x[i + 1] - x[i];
        float t = fabsf_(d1[i]); if (t > m1) m1 = t; a1 += t; s1 += t * t;
        m1 = m1;
    }
    float md1 = a1 / (D - 1);
    f[5] = m1; f[6] = md1; f[7] = sqrtf(s1 / (D - 1) - md1 * md1);
    float m2 = 0.0f, a2 = 0.0f;
    for (int i = 0; i < D - 2; i++) { float t = fabsf_(x[i + 2] - 2.0f * x[i + 1] + x[i]); if (t > m2) m2 = t; a2 += t; }
    f[8] = m2; f[9] = a2 / (D - 2);
    float sh[3];
    for (int s = 0, si = 0; s < 3; s++, si++) {
        int sp = (s + 1) * 16; double l = 0.0, r = 0.0;
        for (int i = 0; i < sp; i++) l += x[i];
        for (int i = sp; i < D; i++) r += x[i];
        sh[si] = fabsf_((float)(r / (D - sp)) - (float)(l / sp));
    }
    f[10] = sh[0] > sh[1] ? (sh[0] > sh[2] ? sh[0] : sh[2]) : (sh[1] > sh[2] ? sh[1] : sh[2]);
    f[11] = sh[1];
    float arl = 0.0f, arr = 0.0f;
    for (int i = 0; i < 31; i++) arl += fabsf_(d1[i]);
    for (int i = 31; i < D - 1; i++) arr += fabsf_(d1[i]);
    f[12] = arr / 32.0f - arl / 31.0f;
    double sl = 0.0, sr2 = 0.0;
    for (int i = 0; i < 32; i++) sl += x[i];
    for (int i = 32; i < D; i++) sr2 += x[i];
    float vl = (float)(sl / 32.0), vr = (float)(sr2 / 32.0), slq = 0.0f, srq = 0.0f;
    for (int i = 0; i < 32; i++) { float t = x[i] - vl; slq += t * t; }
    for (int i = 32; i < D; i++) { float t = x[i] - vr; srq += t * t; }
    f[13] = sqrtf(srq / 32.0f) / (sqrtf(slq / 32.0f) + 1e-6f);
    int zc = 0, zc1 = 0;
    for (int j = 0; j < D - 1; j++)
        if ((x[j] >= mn) != (x[j + 1] >= mn)) { zc++; if (j < 31) zc1++; }
    f[14] = (float)zc; f[15] = (float)(zc - 2 * zc1 < 0 ? -(zc - 2 * zc1) : zc - 2 * zc1);
    float me = 0.0f, ae = 0.0f;
    for (int i = 0; i < D; i++) {
        double s = 0.0;
        for (int o = 0; o < 8; o++) { int j = i + o - 3; j = j < 0 ? 0 : (j > 63 ? 63 : j); s += x[j]; }
        float t = fabsf_(x[i] - (float)(s / 8.0));
        if (t > me) me = t; ae += t;
    }
    f[16] = me; f[17] = ae / D;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf = hd[1], H = hd[2], C = hd[3];
    if (nf < 1 || nf > 1024 || H < 1 || H > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * nf), *acc = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        feat(xi, z);
        for (int j = 0; j < nf; j++) z[j] = (z[j] - mu[j]) / sd[j];
        for (int h = 0; h < H; h++) {
            float a = b1[h];
            const float *w = W1 + (long)h;
            for (int j = 0; j < nf; j++) a += z[j] * w[(long)j * H];
            acc[h] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float a = acc[h];
            if (a != 0.0f) for (int c = 0; c < C; c++) s[c] += a * W2[(long)h * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```