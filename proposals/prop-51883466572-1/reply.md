```hypothesis
Family: label-spikefeat — anomaly-specific engineered features (max deviation from median, max first
difference, half-window mean shift, half-window log-std ratio, half-window log mean-|diff| ratio,
max second difference, mean residual from a 9-sample moving mean) concatenated with the per-byte
ordinal table encoding of label-linear, trained as a single softmax linear model (Adam, same recipe).
Why: the three injected anomaly types (spike, level shift, frequency change) are each directly captured
by one or two of these features, while the raw-byte table keeps whatever the sinusoid phase carries;
linear separation on such features should beat raw pixels alone. Cost stays ~linear in d with tiny
constant feature overhead, so ns/item should be near label-linear.
Falsification: if dev accuracy of this family is <= label-linear's (majority floor = 0.895), or the
feature block adds measurable per-item cost without accuracy gain, the hypothesis fails.
Determinism: fixed seed, single-thread numpy; train twice gives byte-identical weights.
```

```python
"""label-spikefeat: per-byte ordinal table encoding plus 7 engineered anomaly features, softmax linear.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Weights: int32 magic 0x31465053 ('SPF1'), d, F, C; float32 fmu[F], fsd[F], T[d][256][C], Wf[F][C], b[C].
Features (on v = byte*(8/255)-4): 0 max|v-median|, 1 max|diff1|, 2 mean(first32)-mean(last32),
3 log(std1)-log(std2), 4 log(mean|d1| first 31)-log(mean|d1| last 32), 5 max|second diff|,
6 mean over j=3..60 of |v_j - mean(v_{j-3..j+3})|. Features are standardized with train stats."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x31465053


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float32) * np.float32(8.0 / 255.0) - np.float32(4.0)
    n = X.shape[0]
    out = np.empty((n, 7), np.float32)
    vs = np.sort(v, axis=1)
    med = (vs[:, 31] + vs[:, 32]) * np.float32(0.5)
    out[:, 0] = np.abs(v - med[:, None]).max(1)
    d1 = v[:, 1:] - v[:, :-1]
    out[:, 1] = np.abs(d1).max(1)
    out[:, 2] = v[:, :32].mean(1) - v[:, 32:].mean(1)
    s1 = v[:, :32].std(1)
    s2 = v[:, 32:].std(1)
    out[:, 3] = np.log(s1 + 1e-3) - np.log(s2 + 1e-3)
    a1 = np.abs(d1[:, :31]).mean(1)
    a2 = np.abs(d1[:, 31:]).mean(1)
    out[:, 4] = np.log(a1 + 1e-3) - np.log(a2 + 1e-3)
    d2 = v[:, 2:] - np.float32(2.0) * v[:, 1:-1] + v[:, :-2]
    out[:, 5] = np.abs(d2).max(1)
    cs = np.zeros((n, 65), np.float32)
    np.cumsum(v, axis=1, out=cs[:, 1:])
    idx = np.arange(3, 61)
    w = (cs[:, idx + 4] - cs[:, idx - 3]) * np.float32(1.0 / 9.0)
    out[:, 6] = np.abs(v[:, 3:61] - w).mean(1)
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    F = 7
    rng = np.random.default_rng(SEED)
    # per-byte ordinal z-score encoding
    enc = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])
    Zb = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    Fr = feats(X)
    fmu = Fr.mean(0).astype(np.float32)
    fsd = Fr.std(0).astype(np.float32)
    fsd[fsd == 0] = 1.0
    Zf = ((Fr - fmu) / fsd).astype(np.float32)
    Z = np.concatenate([Zb, Zf], axis=1)
    n, k = Z.shape
    W1 = np.zeros((k, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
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

            g = sg(z @ W1 + b1)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, vv = state[i]
                m *= 0.9
                m += 0.1 * gr
                vv *= 0.999
                vv += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    T = np.empty((d, 256, C), np.float32)
    for j in range(d):
        T[j] = enc[j].astype(np.float32) @ W1[j:j + 1]
    Wf = W1[d * 1:].astype(np.float32)  # rows k-d..: the F standardized-feature weights
    out = (struct.pack("<4i", MAGIC, d, F, C)
           + fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
           + T.astype("<f4").tobytes() + Wf.astype("<f4").tobytes()
           + b1.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-spikefeat: ./infer weights.bin in.rec N
 * Features must mirror train.py exactly (float arithmetic): v = byte*(8/255)-4.
 * Weights: magic 'SPF1', d, F, C; fmu[F], fsd[F], T[d][256][C], Wf[F][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define F 7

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

static int cmpf(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void compute_feats(const unsigned char *xb, float *out) {
    float v[D], srt[D], d1[D - 1];
    for (int i = 0; i < D; i++) v[i] = (float)xb[i] * (8.0f / 255.0f) - 4.0f;
    memcpy(srt, v, sizeof srt);
    qsort(srt, D, sizeof(float), cmpf);
    float med = (srt[31] + srt[32]) * 0.5f;
    float m0 = 0.0f;
    for (int i = 0; i < D; i++) { float a = fabsf(v[i] - med); if (a > m0) m0 = a; }
    out[0] = m0;
    float mx = 0.0f;
    for (int i = 0; i < D - 1; i++) {
        d1[i] = v[i + 1] - v[i];
        float a = fabsf(d1[i]); if (a > mx) mx = a;
    }
    out[1] = mx;
    float m1 = 0.0f, m2 = 0.0f;
    for (int i = 0; i < 32; i++) { m1 += v[i]; m2 += v[i + 32]; }
    m1 /= 32.0f; m2 /= 32.0f;
    out[2] = m1 - m2;
    float s1 = 0.0f, s2 = 0.0f;
    for (int i = 0; i < 32; i++) { s1 += (v[i] - m1) * (v[i] - m1); s2 += (v[i + 32] - m2) * (v[i + 32] - m2); }
    s1 = sqrtf(s1 / 32.0f); s2 = sqrtf(s2 / 32.0f);
    out[3] = logf(s1 + 1e-3f) - logf(s2 + 1e-3f);
    float a1 = 0.0f, a2 = 0.0f;
    for (int i = 0; i < 31; i++) a1 += fabsf(d1[i]);
    for (int i = 31; i < 63; i++) a2 += fabsf(d1[i]);
    a1 /= 31.0f; a2 /= 32.0f;
    out[4] = logf(a1 + 1e-3f) - logf(a2 + 1e-3f);
    float mx2 = 0.0f;
    for (int i = 0; i + 2 < D; i++) {
        float a = fabsf(v[i + 2] - 2.0f * v[i + 1] + v[i]);
        if (a > mx2) mx2 = a;
    }
    out[5] = mx2;
    float res = 0.0f;
    for (int j = 3; j <= 60; j++) {
        float w = 0.0f;
        for (int i = j - 3; i <= j + 3; i++) w += v[i];
        w /= 9.0f;
        res += fabsf(v[j] - w);
    }
    out[6] = res / 58.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31465053) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], Fc = hd[2], C = hd[3];
    if (d != D || Fc != F || C < 1 || C > 256 ||
        nw != 16 + 4L * (2 * F + (long)d * 256 * C + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fmu = (const float *)(hd + 4), *fsd = fmu + F;
    const float *T = fsd + F, *Wf = T + (long)d * 256 * C, *b = Wf + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C), *fr = malloc(sizeof(float) * F);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        compute_feats(xi, fr);
        for (int f = 0; f < F; f++) {
            float zf = (fr[f] - fmu[f]) / fsd[f];
            const float *wf = Wf + (long)f * C;
            for (int c = 0; c < C; c++) acc[c] += zf * wf[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```