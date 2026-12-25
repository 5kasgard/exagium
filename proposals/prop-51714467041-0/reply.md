```hypothesis
Family: label-residlin — a linear scorer over engineered residual features of the 64-sample window, with the
feature normalization and weights stored in the weights file (own format, since I own both train.py and infer.c).
Features: per-position z-scored samples (catches level shift vs the average waveform), per-position normalized
first differences (catches isolated ±8sd spikes), per-position normalized second differences and max-abs stats
(catch frequency changes), plus a last-16-minus-first-16 mean-shift feature (catches level shifts directly).
These are the exact signatures of the three injected anomaly types, so a linear model on them should beat
label-linear's generic per-byte tables. Trained with Adam logistic regression, deterministic seed, ~100 epochs
on 4000 rows (seconds, far under limits); inference is ~200 float ops per item, cheaper than a table walk.
Falsification: if dev accuracy is <= label-linear's or the anomalies in the generator are not aligned with these
signatures (e.g. smooth transitions), the feature family fails and this candidate should be dropped.
```

```python
"""label-residlin: linear anomaly scorer on engineered residual features.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (193): per-position z-scored bytes (64), per-position normalized 1st differences (63), normalized
2nd differences (62), 4 window stats: max|z|, max|d1n|, mean(last16)-mean(first16), max|d2n| (each scaled by
its training mean/sd). Adam logistic regression, L2 1e-4, minibatch 64, epochs min(200, ceil(400000/n)).
Weights file: int32 magic 0x31524146, n=64, nfeat=193; float32 mu[64] sd[64] dmu[63] dsd[63] emu[62] esd[62]
qmu[4] qsd[4] w[193] bias."""
import json, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.03, 1e-4, 64, 400000, 200
MAGIC = 0x31524146
D = 64
NF = 64 + 63 + 62 + 4


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_stats(x):
    mu = x.mean(0)
    sd = x.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    dmu, dsd = d1.mean(0), d1.std(0)
    dsd = np.where(dsd == 0, 1.0, dsd)
    emu, esd = d2.mean(0), d2.std(0)
    esd = np.where(esd == 0, 1.0, esd)
    # scalar stats need their own normalization: build them once with position stats, then normalize
    z = (x - mu) / sd
    d1n = (d1 - dmu) / dsd
    d2n = (d2 - emu) / esd
    shift = x[:, 48:].mean(1) - x[:, :16].mean(1)
    ex = np.column_stack([np.abs(z).max(1), np.abs(d1n).max(1), shift, np.abs(d2n).max(1)])
    qmu, qsd = ex.mean(0), ex.std(0)
    qsd = np.where(qsd == 0, 1.0, qsd)
    return [mu, sd, dmu, dsd, emu, esd, qmu, qsd]


def features(x, st):
    mu, sd, dmu, dsd, emu, esd, qmu, qsd = st
    z = (x - mu) / sd
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    d1n = (d1 - dmu) / dsd
    d2n = (d2 - emu) / esd
    shift = x[:, 48:].mean(1) - x[:, :16].mean(1)
    ex = np.column_stack([np.abs(z).max(1), np.abs(d1n).max(1), shift, np.abs(d2n).max(1)])
    ex = (ex - qmu) / qsd
    return np.hstack([z, d1n, d2n, ex])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    x = X.astype(np.float64)
    st = compute_stats(x)
    Z = features(x, st).astype(np.float64)
    assert Z.shape[1] == NF
    rng = np.random.default_rng(SEED)
    w = np.zeros(NF)
    b = 0.0
    m = np.zeros(NF); v = np.zeros(NF); mb = 0.0; vb = 0.0
    t = 0
    for _ in range(min(MAX_EPOCHS, -(-SAMPLES // n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zb, yy = Z[idx], y[idx]
            p = 1.0 / (1.0 + np.exp(-(zb @ w + b)))
            g = (p - yy) / len(yy)
            gw = zb.T @ g + L2 * w
            gb = g.sum()
            t += 1
            m = 0.9 * m + 0.1 * gw
            v = 0.999 * v + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, D, NF)
    for a in st:
        out += a.astype("<f8").astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + np.array([b], np.float64).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-residlin: ./infer weights.bin in.rec N
 * Reads weights (magic 0x31524146, n=64, nfeat=193, then float32 mu[64] sd[64] dmu[63] dsd[63] emu[62]
 * esd[62] qmu[4] qsd[4] w[193] bias), scores each 64-byte window, writes 1 byte per item (1 = anomaly,
 * i.e. score > 0). Feature order matches train.py exactly. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 193
#define MAGIC 0x31524146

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
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t mg, dn, fn;
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&mg, wb, 4); memcpy(&dn, wb + 4, 4); memcpy(&fn, wb + 8, 4);
    if (mg != MAGIC || dn != D || fn != NF) { fprintf(stderr, "bad weights\n"); return 3; }
    long nfloat = 2L * D + 2L * (D - 1) + 2L * (D - 2) + 2L * 4 + NF + 1;
    if (nw != 12 + 4L * nfloat) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12);
    const float *sd = mu + D;
    const float *dmu = sd + D;
    const float *dsd = dmu + (D - 1);
    const float *emu = dsd + (D - 1);
    const float *esd = emu + (D - 2);
    const float *qmu = esd + (D - 2);
    const float *qsd = qmu + 4;
    const float *w = qsd + 4;
    const float bias = *(qsd + 4 + NF);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[NF];
    float xb[D], d1[D - 1], d2[D - 2];
    unsigned char out[1];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int j = 0; j < D; j++) xb[j] = (float)xi[j];
        float score = bias;
        float maz = 0.0f, ma1 = 0.0f, ma2 = 0.0f, shift = 0.0f;
        for (int j = 0; j < D; j++) {
            f[j] = (xb[j] - mu[j]) / sd[j];
            if (f[j] > maz) maz = f[j];
            if (-f[j] > maz) maz = -f[j];
            score += w[j] * f[j];
        }
        for (int j = 0; j < D - 1; j++) {
            d1[j] = xb[j + 1] - xb[j];
            f[D + j] = (d1[j] - dmu[j]) / dsd[j];
            if (f[D + j] > ma1) ma1 = f[D + j];
            if (-f[D + j] > ma1) ma1 = -f[D + j];
            score += w[D + j] * f[D + j];
        }
        for (int j = 0; j < D - 2; j++) {
            d2[j] = xb[j + 2] - 2.0f * xb[j + 1] + xb[j];
            f[64 + 63 + j] = (d2[j] - emu[j]) / esd[j];
            if (f[64 + 63 + j] > ma2) ma2 = f[64 + 63 + j];
            if (-f[64 + 63 + j] > ma2) ma2 = -f[64 + 63 + j];
            score += w[64 + 63 + j] * f[64 + 63 + j];
        }
        float s16 = 0.0f;
        for (int j = 0; j < 16; j++) s16 += xb[D - 16 + j] - xb[j];
        shift = s16 / 16.0f;
        f[189] = maz;
        f[190] = ma1;
        f[191] = (shift - qmu[2]) / qsd[2];
        f[192] = ma2;
        /* qmu/qsd order matches training: [max|z|, max|d1n|, shift, max|d2n|] */
        f[189] = (maz - qmu[0]) / qsd[0];
        f[190] = (ma1 - qmu[1]) / qsd[1];
        score += w[189] * f[189] + w[190] * f[190] + w[191] * f[191] + w[192] * f[192];
        out[0] = score > 0.0f ? 1 : 0;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```