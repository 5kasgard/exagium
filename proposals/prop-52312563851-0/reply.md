```hypothesis
Family: label-difftable — a one-hot linear model over 189 byte-valued features computed from each 64-sample
window: the 64 raw bytes, 63 first differences, and 62 second differences (each quantized to one byte).
Why it should do well: anomalies here are local-shape events, not absolute levels. A spike is an extreme
second difference; a level shift is two same-sign first differences with flat surroundings; a frequency
change is many mid-range second differences. Raw-byte models (label-linear) only see monotone level
information and cannot express "extreme in either direction relative to the window's own baseline";
difference features remove the unknown sinusoid baseline and make these events linearly separable.
Inference stays pure table lookups (189 adds over 2 classes), so cost per item should be a few thousand
instructions — near the cheap end of the frontier (anofeat 0.9815 at ~unlisted, featlog 0.9705 at 4433).
Falsification: if dev accuracy <= ~0.96 (label-linear-level) or if diff features cannot separate the three
anomaly types, the family fails; training accuracy near ceiling but dev accuracy near the majority floor
would indicate overfitting to spurious byte identities.
```

```python
"""Difference-feature table family (label-difftable) for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per 64-byte window: 64 raw bytes, 63 first differences, 62 second differences, each quantized
to one byte (0..255). One-hot (256-way) per feature, linear softmax classifier, Adam lr 3e-3, L2 1e-4,
minibatch 64, epochs min(200, ceil(600000 / n)).
Weights format: int32 magic 0x41464431, F (feature count), H (=0), C; float32 T[F][256][C]; float32 b[C].
"""
import json, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 200
MAGIC = 0x41464431  # "AFD1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.int16)
    d1 = x[:, 1:] - x[:, :-1]                     # (n, d-1)
    d2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]    # (n, d-2)
    q1 = ((np.clip(d1 + 255, 0, 511) + 1) // 2).astype(np.uint8)
    q2 = ((np.clip(d2 + 510, 0, 1020) + 2) // 4).astype(np.uint8)
    return np.concatenate([X, q1, q2], axis=1)    # (n, 3d-3)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    nf = F.shape[1]
    idx = F.astype(np.int64) + 256 * np.arange(nf)          # flat table indices, (n, nf)
    rng = np.random.default_rng(SEED)
    T = np.zeros((nf * 256, C), np.float32)
    b = np.zeros(C, np.float32)
    mT, vT = np.zeros_like(T), np.zeros_like(T)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    n, t = len(y), 0
    for _ in range(min(MAX_EPOCHS, -(-SAMPLES // n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            sel = order[s:s + BATCH]
            ib, yb = idx[sel], y[sel]
            sc = T[ib].sum(axis=1) + b
            sc = sc - sc.max(axis=1, keepdims=True)
            P = np.exp(sc)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yb)), yb] -= 1.0
            g = (P / len(yb)).astype(np.float32)
            t += 1
            gT = L2 * T
            np.add.at(gT, ib, g[:, None, :])
            gb = g.sum(axis=0)
            mT *= 0.9; mT += 0.1 * gT; vT *= 0.999; vT += 0.001 * gT * gT
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            T -= LR * (mT / (1 - 0.9 ** t)) / (np.sqrt(vT / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, nf, 0, C)
    out += T.reshape(nf, 256, C).astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Difference-feature table family: ./infer weights.bin in.rec N
 * Each input record is 64 raw bytes; we compute 189 byte features (raw, first diffs, second diffs)
 * and accumulate a per-feature per-byte-value score table over C classes. Output: one byte per
 * record, the argmax class (first max wins).
 * Weights format (from train.py): int32 magic 0x41464431, F, H(=0), C; float32 T[F][256][C]; float32 b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RAW 64
#define MAGIC 0x41464431

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C < 1 || C > 256 || F != 3 * RAW - 3 ||
        nw != 16 + 4L * ((long)F * 256 * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b = T + (long)F * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char f[3 * RAW - 3];
    float *acc = malloc(sizeof(float) * C);
    if (!acc) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != RAW) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, RAW); return 3; }
        /* features: raw bytes */
        memcpy(f, xi, RAW);
        /* first differences: q = clip(d + 255, 0, 511), then (q + 1) >> 1 */
        for (int j = 0; j < RAW - 1; j++) {
            int t = (int)xi[j + 1] - (int)xi[j] + 255;
            if (t < 0) t = 0; if (t > 511) t = 511;
            f[RAW + j] = (unsigned char)((t + 1) >> 1);
        }
        /* second differences: q = clip(d2 + 510, 0, 1020), then (q + 2) >> 2 */
        for (int j = 0; j < RAW - 2; j++) {
            int t = (int)xi[j + 2] - 2 * (int)xi[j + 1] + (int)xi[j] + 510;
            if (t < 0) t = 0; if (t > 1020) t = 1020;
            f[2 * RAW - 1 + j] = (unsigned char)((t + 2) >> 2);
        }
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int j = 0; j < F; j++) {
            const float *t = T + ((long)j * 256 + f[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```