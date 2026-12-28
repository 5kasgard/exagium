```hypothesis
Family: label-ebm — a cyclic gradient-boosted additive model (GAM / EBM-style) over the card's per-byte bins.
Each feature gets a 256-entry step function; a handful of pairwise interaction tables (chosen by Newton gain
on train, deterministic) capture the known Adult interactions (age×hours, age×capital-gain, education×occupation...).
Why it should do well: boosting on per-bin Newton steps is the right inductive bias for quantile-binned tabular
data (same reason label-gbdt wins), but the additive structure regularizes better than deep trees on 26k rows,
and inference is just 14 + P table lookups + adds — near label-linear cost (~10x cheaper than gbdt).
Expected: dev accuracy ≈ 0.865–0.875 at well under 1000 Ir/item, i.e. beats label-gbdt outright or matches it
at ~1/8 the cost. Falsification: if dev accuracy stays below label-linear (0.8524), the additive bias is too
weak on this task and the family should be dropped.
```

```python
"""label-ebm: cyclic gradient-boosted additive model (GAM/EBM) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Each byte column contributes a 256-entry step table; the top-NPAIRS column pairs (by single-pass Newton gain on
train, tie-broken by column index) contribute 256x256 interaction tables. Logistic loss, cyclic updates.
Weights format: int32 magic 0x314D4245, d, P, 0; float32 f1[d][256]; float32 bias; int32 pairs[P][2];
float32 f2[P][256*256]. Inference: logit = bias + sum_j f1[j][x_j] + sum_p f2[p][x_a*256 + x_b]."""
import json, struct, sys

import numpy as np

MAGIC = 0x314D4245  # "EBM1"
LR1, LR2, LAM1, LAM2, ROUNDS, NPAIRS = 0.15, 0.15, 8.0, 25.0, 400, 6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(s):
    return 1.0 / (1.0 + np.exp(-np.clip(s, -30.0, 30.0)))


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    cols = [X[:, j] for j in range(d)]

    # Pick pairwise interactions deterministically: rank all pairs by one-pass Newton gain, take the best.
    score = np.zeros(n)
    gains = []
    for a in range(d):
        for b in range(a + 1, d):
            idx = cols[a] * 256 + cols[b]
            p = sigmoid(score)
            G = np.bincount(idx, weights=y - p, minlength=65536)
            Hh = np.bincount(idx, weights=p * (1.0 - p), minlength=65536)
            gains.append((-float((G * G / (Hh + LAM2)).sum()), a, b))
    gains.sort()
    pairs = [(a, b) for _, a, b in gains[:NPAIRS]]

    f1 = np.zeros((d, 256))
    f2 = np.zeros((len(pairs), 65536))
    bias = 0.0
    score = np.zeros(n)
    for _ in range(ROUNDS):
        p = sigmoid(score)
        u = LR1 * (y - p).sum() / ((p * (1.0 - p)).sum() + LAM1)
        bias += u
        score += u
        for j in range(d):
            p = sigmoid(score)
            G = np.bincount(cols[j], weights=y - p, minlength=256)
            Hh = np.bincount(cols[j], weights=p * (1.0 - p), minlength=256)
            u = LR1 * G / (Hh + LAM1)
            f1[j] += u
            score += u[cols[j]]
        for pi, (a, b) in enumerate(pairs):
            p = sigmoid(score)
            idx = cols[a] * 256 + cols[b]
            G = np.bincount(idx, weights=y - p, minlength=65536)
            Hh = np.bincount(idx, weights=p * (1.0 - p), minlength=65536)
            u = LR2 * G / (Hh + LAM2)
            f2[pi] += u
            score += u[idx]

    out = struct.pack("<4i", MAGIC, d, len(pairs), 0)
    out += f1.astype("<f4").tobytes()
    out += struct.pack("<f", bias)
    for a, b in pairs:
        out += struct.pack("<2i", a, b)
    out += f2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ebm: boosted additive model (GAM) over per-byte bin tables + pairwise interaction tables.
 * ./infer weights.bin in.rec N — one output byte per record (class index; single logit, >0 => class 1).
 * Weights: int32 magic 0x314D4245, d, P, 0; float32 f1[d*256]; float32 bias; int32 pairs[P][2];
 * float32 f2[P][65536]. Record is d bytes; output record is 1 byte. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "EBM1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd0, hd_d, hd_P;
    memcpy(&hd0, wb + 0, 4); memcpy(&hd_d, wb + 4, 4); memcpy(&hd_P, wb + 8, 4);
    long d = hd_d, P = hd_P;
    if (d < 1 || d > 4096 || P < 0 || P > 4096) { fprintf(stderr, "bad header\n"); return 3; }
    long expect = 16 + 4L * d * 256 + 4 + 8L * P + 4L * P * 65536;
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *f1 = (const float *)(wb + 16);
    float bias; memcpy(&bias, wb + 16 + 4L * d * 256, 4);
    const int32_t *pairs = (const int32_t *)(wb + 16 + 4L * d * 256 + 4);
    const float *f2 = (const float *)(wb + 16 + 4L * d * 256 + 4 + 8L * P);
    for (long p = 0; p < P; p++)
        if (pairs[2 * p] < 0 || pairs[2 * p] >= d || pairs[2 * p + 1] < 0 || pairs[2 * p + 1] >= d) {
            fprintf(stderr, "bad pair\n"); return 3;
        }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != d) { fprintf(stderr, "item %ld is %u bytes, not %ld\n", i, k, d); return 3; }
        float s = bias;
        for (long j = 0; j < d; j++) s += f1[j * 256 + xi[j]];
        for (long p = 0; p < P; p++) {
            long a = pairs[2 * p], b = pairs[2 * p + 1];
            s += f2[p * 65536 + (long)xi[a] * 256 + xi[b]];
        }
        unsigned char out = s > 0.0f ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```