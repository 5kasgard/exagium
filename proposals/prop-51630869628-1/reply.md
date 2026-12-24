```hypothesis
Family: label-robfeat — logistic regression on handcrafted robust time-series features instead of per-byte tables.
The three anomaly types are local/differential (spike, level shift, frequency change), but per-byte linear
tables can only weight each byte position independently, so they poorly capture within-window structure.
Features per position: decoded value, deviation from window median (spike), first and second differences
(frequency change); globals: sd, half-window mean shift (level shift), maxima and mean |d1|. A linear model
over these standardized features should separate anomalous windows better than label-linear, at similar or
lower inference cost (no 256-entry tables). If dev accuracy does not exceed label-linear's, the hypothesis
is refuted and the features should be dropped.
```

```python
"""label-robfeat: logistic regression on robust time-series features for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Per position j: s_j (decoded), |s_j - median|, d1_j, d2_j; globals: sd, |half-mean shift|, max|s-med|,
max|d1|, max|d2|, mean|d1|. All features standardized with training mean/sd. Adam logistic, lr 3e-3,
L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Weights: int32 magic 0x52463131, F, C; float32 mu[F], inv[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, d) uint8 -> feature matrix (n, 4d + 6)
    s = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = s.shape
    med = np.median(s, axis=1, keepdims=True)
    p_med = np.abs(s - med)
    d1 = np.zeros_like(s); d1[:, 1:] = s[:, 1:] - s[:, :-1]
    d2 = np.zeros_like(s); d2[:, 2:] = s[:, 2:] - 2 * s[:, 1:-1] + s[:, :-2]
    sd = s.std(axis=1)
    half = np.abs(s[:, :d // 2].mean(axis=1) - s[:, d - d // 2:].mean(axis=1))
    g = np.stack([sd, half, p_med.max(axis=1), np.abs(d1).max(axis=1),
                  np.abs(d2).max(axis=1), np.abs(d1[:, 1:]).mean(axis=1)], axis=1)
    return np.concatenate([s, p_med, d1, d2, g], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X).astype(np.float64)
    mu, sd = F.mean(axis=0), F.std(axis=0); sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32); b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True); P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            g = sg(z @ W + b)
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x52463131, k, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-robfeat inference: ./infer weights.bin in.rec N
 * Recomputes the same robust features in C, standardizes with stored mu/inv, argmax over C classes.
 * Weights: magic 0x52463131, int32 F, C, pad; float32 mu[F], inv[F], W[F][C], b[C]. */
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

static int cmpf(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52463131) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || C < 1 || C > 256 || nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *inv = mu + F;
    const float *W = inv + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * F), *sc = malloc(sizeof(float) * C), *tmp = malloc(sizeof(float) * 8);
    if (!s || !sc || !tmp) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (int)k;
        if (4 * d + 6 != F) { fprintf(stderr, "item %ld is %u bytes, feature mismatch\n", i, k); return 3; }
        if (d < 2) { fprintf(stderr, "item too short\n"); return 3; }
        float *sv = malloc(sizeof(float) * d);
        if (!sv) { fprintf(stderr, "oom\n"); return 3; }
        double sum = 0;
        for (int j = 0; j < d; j++) { sv[j] = xi[j] * (8.0f / 255.0f) - 4.0f; sum += sv[j]; }
        memcpy(tmp, sv, sizeof(float) * d);
        qsort(tmp, d, sizeof(float), cmpf);
        float med = d % 2 ? tmp[d / 2] : 0.5f * (tmp[d / 2 - 1] + tmp[d / 2]);
        for (int j = 0; j < d; j++) {
            s[j] = sv[j];
            s[d + j] = sv[j] - med; if (s[d + j] < 0) s[d + j] = -s[d + j];
            s[2 * d + j] = j ? sv[j] - sv[j - 1] : 0.0f;
            s[3 * d + j] = j > 1 ? sv[j] - 2 * sv[j - 1] + sv[j - 2] : 0.0f;
        }
        double var = 0, ad1 = 0, m1 = 0, m2 = 0;
        float mpmed = 0, md1 = 0, md2 = 0;
        int h = d / 2;
        for (int j = 0; j < d; j++) {
            double e = sv[j] - sum / d; var += e * e;
            if (j < h) m1 += sv[j];
            if (j >= d - h) m2 += sv[j];
            if (s[d + j] > mpmed) mpmed = s[d + j];
            float a1 = s[2 * d + j] < 0 ? -s[2 * d + j] : s[2 * d + j];
            if (a1 > md1) md1 = a1;
            if (j >= 1) ad1 += a1;
            float a2 = s[3 * d + j] < 0 ? -s[3 * d + j] : s[3 * d + j];
            if (a2 > md2) md2 = a2;
        }
        float sdv = (float)(var / d), half = (float)(m1 / h - m2 / h);
        if (half < 0) half = -half;
        if (sdv < 0) sdv = -sdv; sdv = sdv > 0 ? (float)1.0 / (float)1.0 * sdv : 0; /* sqrt below */
        sdv = (float)sqrt((double)sdv);
        int g = 4 * d;
        s[g] = sdv; s[g + 1] = half; s[g + 2] = mpmed; s[g + 3] = md1;
        s[g + 4] = md2; s[g + 5] = (float)(ad1 / (d - 1));
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int f = 0; f < F; f++) {
            float v = (s[f] - mu[f]) * inv[f];
            if (v != v) continue; /* guard NaN */
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) sc[c] += v * wf[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char rec[1] = {best};
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout); fwrite(rec, 1, 1, stdout);
        free(sv);
    }
    return 0;
}
```