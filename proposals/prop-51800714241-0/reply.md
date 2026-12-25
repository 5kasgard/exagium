```hypothesis
Family: label-diff-logreg — a linear classifier over handcrafted temporal-difference features of the decoded window
(decoded samples v[64], first diffs d1[63], second diffs d2[62], plus |d1| and |d2|), z-scored with training stats.
Rationale: label-linear sees only raw bytes through per-byte lookup tables and cannot express temporal structure;
spikes produce huge |d2|, level shifts produce sustained same-sign d1, frequency changes inflate |d1|/|d2| energy —
so a linear model on difference features should separate the 10% anomalies far better while keeping inference cost
similar (one dot product over ~314 features). Training is plain Adam logistic regression in numpy: fast, fully
deterministic, well within limits. Falsification: if dev accuracy of this family is <= label-linear's dev accuracy
(or not better at equal/lower cost per item), the temporal features add nothing and the family fails.
```

```python
"""label-diff-logreg: logistic regression over temporal-difference features for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window (all float64 from the raw bytes): decoded samples v = b*(8/255)-4 (d of them),
first differences (d-1), second differences (d-2), |first diffs|, |second diffs|. Each feature is z-scored
with training mean/std. Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
weights.bin: int32 magic 0x44464C31, nfeat, C, 0; float32 mu[nf], sd[nf], W[nf*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44464C31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, n=2, axis=1)
    return np.concatenate([v, d1, d2, np.abs(d1), np.abs(d2)], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    F = features(X)
    nf = F.shape[1]
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W = np.zeros((nf, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, nf, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-diff-logreg inference: ./infer weights.bin in.rec N
 * Recomputes the same difference features as train.py from the raw bytes, z-scores with stored stats,
 * and emits the argmax class per record (first max wins). Format: see train.py. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2];
    if (nf < 1 || C < 1 || C > 256 || nw != 16 + 4L * (3L * (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + nf;
    const float *W = sd + nf;
    const float *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * nf);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (nf + 2) / 5; /* d + (d-1) + (d-2) + (d-1) + (d-2) = 5d-4 */
        if ((int)k != d || nf != 5 * d - 4) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) v[j] = (double)xi[j] * (8.0 / 255.0) - 4.0;
        int o = d;
        for (int j = 0; j + 1 < d; j++) { v[o + j] = v[j + 1] - v[j]; v[o + (d - 1) + j] = v[o + j] < 0 ? -v[o + j] : v[o + j]; }
        o += 2 * (d - 1);
        for (int j = 0; j + 2 < d; j++) {
            double dd = v[j + 2] - 2.0 * v[j + 1] + v[j];
            v[o + j] = dd; v[o + (d - 2) + j] = dd < 0 ? -dd : dd;
        }
        for (int c = 0; c < C; c++) s[c] = (double)b[c];
        for (int f = 0; f < nf; f++) {
            double z = (v[f] - (double)mu[f]) / (double)sd[f];
            for (int c = 0; c < C; c++) s[c] += z * (double)W[(long)f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```