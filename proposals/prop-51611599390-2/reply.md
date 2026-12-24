```hypothesis
Family: label-deltatab — a two-class linear scorer over (a) a per-position lookup table on the raw byte value and (b) a per-position lookup table on the clamped first difference x[j]-x[j-1].
Why it should do well: the three anomaly types are all local, temporal events. An injected spike produces two large consecutive deltas; a level shift produces one large mid-window delta; a frequency change alters the delta pattern. Raw-value tables (label-linear) see none of this because the byte alphabet is shared across a sinusoid that drifts in phase and offset; delta tables are phase-invariant, so anomalies stand out against any baseline sinusoid. Tables are learned directly from data (no hand-tuned thresholds), full-batch Adam is deterministic, and inference is two float table lookups per byte — cheaper per item than label-linear's hidden layer and likely more accurate.
What would show it does not: if dev accuracy of label-deltatab is not above label-linear's on this card (or not equal at lower ns/item), the delta features are redundant with the raw-value features and the family should be dropped.
```

```python
"""label-deltatab: per-position value table + per-position clamped-delta table, logistic scorer.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: full-batch Adam, no RNG)
Weights: int32 magic 0x544C4431, d, bins (2*CLAMP+1), C=2; float32 V[d][256], D[d-1][bins], bias float32.
Score = bias + sum_j V[j][x[j]] + sum_j D[j][clamp(x[j+1]-x[j], -CLAMP..CLAMP)+CLAMP]; class 1 iff score > 0."""
import json, struct, sys

import numpy as np

CLAMP = 64
EPOCHS, LR, L2 = 600, 0.1, 3e-4
MAGIC = 0x544C4431


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    bins = 2 * CLAMP + 1
    D = np.clip(np.diff(X.astype(np.int16), axis=1), -CLAMP, CLAMP) + CLAMP  # n x (d-1)
    jd = np.arange(d)
    jd2 = np.arange(d - 1)

    V = np.zeros((d, 256))
    Dl = np.zeros((d - 1, bins))
    bias = 0.0
    params = [V, Dl, np.array([bias])]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    for t in range(1, EPOCHS + 1):
        s = V[jd, X].sum(axis=1) + Dl[jd2, D].sum(axis=1) + bias
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        gV = np.empty((d, 256))
        for j in range(d):
            gV[j] = np.bincount(X[:, j], weights=g, minlength=256) + L2 * V[j]
        gD = np.empty((d - 1, bins))
        for j in range(d - 1):
            gD[j] = np.bincount(D[:, j], weights=g, minlength=bins) + L2 * Dl[j]
        gb = np.array([g.sum()])
        grads = [gV, gD, gb]
        for i, pr in enumerate(params):
            m[i] = 0.9 * m[i] + 0.1 * grads[i]
            v[i] = 0.999 * v[i] + 0.001 * grads[i] * grads[i]
            pr -= LR * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        V, Dl, (bias,) = params[0], params[1], params[2]

    out = struct.pack("<4i", MAGIC, d, bins, 2)
    out += V.astype("<f4").tobytes()
    out += Dl.astype("<f4").tobytes()
    out += struct.pack("<f", bias)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-deltatab inference: ./infer weights.bin in.rec N
 * Weight format (see train.py): int32 magic 0x544C4431, d, bins, C(=2);
 * float32 V[d][256]; float32 D[d-1][bins]; float32 bias.
 * score = bias + sum_j V[j][x[j]] + sum_j D[j][clamp(x[j+1]-x[j])];
 * output byte = (score > 0) ? 1 : 0. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x544C4431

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != (int32_t)MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = hd[1], bins = hd[2], C = hd[3];
    if (d < 2 || C != 2 || bins < 3 ||
        nw != 16 + 4L * ((long)d * 256 + (long)(d - 1) * bins + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *V = (const float *)(hd + 4);
    const float *D = V + (long)d * 256;
    float bias;
    memcpy(&bias, D + (long)(d - 1) * bins, sizeof(float));
    int clamp = (bins - 1) / 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float s = bias;
        for (int j = 0; j < d; j++) s += V[(long)j * 256 + xi[j]];
        for (int j = 0; j + 1 < d; j++) {
            int dv = (int)xi[j + 1] - (int)xi[j];
            if (dv > clamp) dv = clamp;
            if (dv < -clamp) dv = -clamp;
            s += D[(long)j * bins + dv + clamp];
        }
        unsigned char out = s > 0.0f ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```