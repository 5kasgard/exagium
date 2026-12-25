```hypothesis
Family: label-resid — supervised logistic model over hand-crafted residual features of the 64-sample window
(raw byte tables, first-difference tables, second-difference tables, plus 4 window-level scalars:
mean |d1|, mean |d2|, last16-mean minus first16-mean, max |d1|).

Why it should do well: the three anomaly types have different signatures — spikes give huge d1/d2 at one
position, level shifts give one large d1 plus a nonzero last16-first16 contrast, frequency changes raise
mean |d1| and |d2| across the window. Plain label-linear sees only raw bytes and cannot express window-wide
|derivative| energy; the diff tables plus scalars add exactly these at tiny cost (189 table lookups vs 64).

Cost: no hidden layer, ~250 float adds per item — same order as label-linear, still far below MLPs.

What would show it does not: if dev accuracy is at or below label-linear's (i.e. the raw-byte tables alone
already capture everything), the added derivative channels are redundant and the family should be dropped.
```

```python
"""label-resid: logistic model over raw-byte, first-diff and second-diff per-position tables plus
window-level scalars (mean|d1|, mean|d2|, last16-first16 mean contrast, max|d1|).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: full-batch Adam, no RNG)
Weights format: int32 magic 0x54424C33, d=64, C, nglob=4; float32
T0[d][256][C], T1[d-1][511][C], T2[d-2][1021][C], Wg[4][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x54424C33
LR, L2, ITERS = 0.1, 1e-4, 500


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    ix = X.astype(np.int16)
    d1 = np.diff(ix, axis=1)          # (n, d-1) in [-255,255]
    d2 = np.diff(d1, axis=1)          # (n, d-2) in [-510,510]
    off1 = d * 256
    off2 = off1 + (d - 1) * 511
    idx = np.empty((n, d + (d - 1) + (d - 2)), dtype=np.int64)
    for j in range(d):
        idx[:, j] = j * 256 + X[:, j]
    for j in range(d - 1):
        idx[:, d + j] = off1 + j * 511 + (d1[:, j] + 255)
    for j in range(d - 2):
        idx[:, d + (d - 1) + j] = off2 + j * 1021 + (d2[:, j] + 510)
    g = np.stack([
        np.abs(d1).mean(axis=1) / 8.0,
        np.abs(d2).mean(axis=1) / 8.0,
        (ix[:, -16:].mean(axis=1) - ix[:, :16].mean(axis=1)) / 64.0,
        np.abs(d1).max(axis=1) / 128.0,
    ], axis=1)
    return idx, g, off2 + (d - 2) * 1021


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    idx, Xg, F = features(X)
    nfeat = idx.shape[1]

    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    G = np.zeros((F, C))
    Wg = np.zeros((Xg.shape[1], C))
    b = np.zeros(C)
    params = [G, Wg, b]
    state = [[np.zeros_like(p), np.zeros_like(p)] for p in params]
    t = 0
    for _ in range(ITERS):
        S = G[idx].sum(axis=1) + Xg @ Wg + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        R = (P - Y) / n
        grads = [np.zeros_like(G), Xg.T @ R + L2 * Wg, R.sum(axis=0)]
        np.add.at(grads[0], idx.ravel(), np.repeat(R, nfeat, axis=0))
        grads[0] += L2 * G
        t += 1
        for p, gr, (m, v) in zip(params, grads, state):
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    off1 = d * 256
    off2 = off1 + (d - 1) * 511
    out = struct.pack("<4i", MAGIC, d, C, Xg.shape[1])
    out += G[:off1].astype("<f4").tobytes()
    out += G[off1:off2].astype("<f4").tobytes()
    out += G[off2:].astype("<f4").tobytes()
    out += Wg.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Features per 64-byte record: raw bytes, first diffs, second diffs (table lookups) plus 4 scalars.
 * Weights format (see train.py): MAGIC,d,C,nglob; T0[d][256][C] T1[d-1][511][C] T2[d-2][1021][C] Wg[4][C] b[C]. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]);
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54424C33) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], ng = hd[3];
    if (d < 3 || C != 2 || ng != 4 || nw != 16 + 4L * 2 * ((long)d * 256 + (d - 1) * 511 + (d - 2) * 1021 + 4 + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T0 = (const float *)(hd + 4);
    const float *T1 = T0 + (long)d * 256 * 2;
    const float *T2 = T1 + (long)(d - 1) * 511 * 2;
    const float *Wg = T2 + (long)(d - 2) * 1021 * 2;
    const float *b = Wg + 4 * 2;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        const unsigned char *xi = x + pos + 4;
        pos += 4 + k;
        int s0 = 0, s1 = 0;
        for (int j = 0; j < d; j++) {
            const float *t = T0 + ((long)j * 256 + xi[j]) * 2;
            s0 += t[0]; s1 += t[1];
        }
        int prev = 0, prev2 = 0;
        long abs1 = 0, abs2 = 0, a1s = 0, a2s = 0;
        long long first16 = 0, last16 = 0;
        int maxabs1 = 0;
        for (int j = 0; j < d - 1; j++) {
            int dv = (int)xi[j + 1] - (int)xi[j];
            const float *t = T1 + ((long)j * 511 + (dv + 255)) * 2;
            s0 += t[0]; s1 += t[1];
            int a = dv < 0 ? -dv : dv;
            abs1 += a; if (a > maxabs1) maxabs1 = a;
            if (j < 16) first16 += xi[j + 1];
            if (j >= d - 17) last16 += xi[j + 1];
            if (j > 0) {
                int d2v = dv - prev;
                const float *u = T2 + ((long)(j - 1) * 1021 + (d2v + 510)) * 2;
                s0 += u[0]; s1 += u[1];
                int a2 = d2v < 0 ? -d2v : d2v;
                abs2 += a2;
            }
            prev = dv;
            (void)prev2; (void)a1s; (void)a2s;
        }
        /* scalars must match train.py exactly */
        long long f16 = 0, l16 = 0;
        for (int j = 0; j < 16; j++) f16 += xi[j];
        for (int j = d - 16; j < d; j++) l16 += xi[j];
        float g[4];
        g[0] = (float)((double)abs1 / (d - 1) / 8.0);
        g[1] = (float)((double)abs2 / (d - 2) / 8.0);
        g[2] = (float)(((double)l16 / 16.0 - (double)f16 / 16.0) / 64.0);
        g[3] = (float)(maxabs1 / 128.0);
        double sc[2];
        sc[0] = b[0]; sc[1] = b[1];
        for (int c = 0; c < 2; c++) {
            sc[c] += s0 * 1.0; /* placeholder avoided below */
        }
        /* table sums are already split per class: add globals */
        double score[2];
        score[0] = (double)s0 + (double)Wg[0] * g[0] + (double)Wg[2] * g[1] + (double)Wg[4] * g[2] + (double)Wg[6] * g[3] + b[0];
        score[1] = (double)s1 + (double)Wg[1] * g[0] + (double)Wg[3] * g[1] + (double)Wg[5] * g[2] + (double)Wg[7] * g[3] + b[1];
        (void)sc;
        out1 = score[1] > score[0] ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```