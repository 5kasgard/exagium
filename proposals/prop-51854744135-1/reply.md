```hypothesis
Family: label-tsf — time-series feature tables. Instead of learning from raw bytes, train.py derives
anomaly-sensitive per-position features (raw value, first difference, second difference, residual from a
9-sample running median, local range) and fits a softmax classifier over quantized feature bins with Adam.
Why it should do well: the three injected anomalies are exactly what these features expose — spikes make
huge first/second differences, level shifts make one large first difference plus a persistent median residual,
frequency changes inflate second differences and local range. A linear model on raw bytes must approximate
these from cross-position weight patterns; here each feature bin gets its own weight directly, so far fewer
effective parameters per useful direction and better sample efficiency on 4000 windows.
Inference is still cheap: ~64 small window ops plus ~320 table lookups per item, comparable to label-linear.
Result that would show it does not: dev accuracy at or below label-linear's, meaning the handcrafted
features miss the anomaly distribution and raw-byte weights were already sufficient.
```

```python
"""label-tsf: time-series feature tables for fixed-length byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Per-position features: raw byte, first difference, second difference, residual vs 9-sample running
median (replicate-padded edges), local range over the same window. Each feature is quantized to a bin;
a softmax classifier over (position, bin) one-hot weights is trained with Adam, L2, minibatch 64.
Weights format: int32 magic 0x54534631, d, C, G; per group: int32 npos, nbins, then float32 table
[npos*nbins*C] (index ((pos*nbins)+bin)*C+c); finally float32 bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 5e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534631
BINS = [256, 511, 1021, 511, 256]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.int32)
    n, d = X.shape
    pad = np.pad(X, ((0, 0), (4, 4)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 9, axis=1)  # (n, d, 9)
    med = np.median(win, axis=2).astype(np.int32)
    d1 = np.zeros((n, d - 1), np.int32); d1[:, :] = X[:, 1:] - X[:, :-1]
    d2 = np.zeros((n, d - 2), np.int32); d2[:, :] = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]
    f = [X.copy(),
         np.clip(d1, -255, 255) + 255,
         np.clip(d2, -510, 510) + 510,
         np.clip(X - med, -255, 255) + 255,
         win.max(axis=2) - win.min(axis=2)]
    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    f = features(X)
    npos = [fv.shape[1] for fv in f]
    F = sum(npos)
    # global row index per (group, position): pos * nbins + bin
    idxg = np.concatenate([fv + (np.arange(p) * b)[None, :]
                           for fv, p, b in zip(f, npos, BINS)], axis=1)  # (n, F)
    W = [np.zeros((p * b, C), np.float32) for p, b in zip(npos, BINS)]
    bias = np.zeros(C, np.float32)
    mW = [np.zeros_like(w) for w in W]; vW = [np.zeros_like(w) for w in W]
    mb = np.zeros_like(bias); vb = np.zeros_like(bias)
    rng = np.random.default_rng(SEED)
    t = 0
    starts = np.concatenate([[0], np.cumsum(npos)])
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            idb, yb = idxg[idx], y[idx]
            B = len(idx)
            sc = np.tile(bias, (B, 1))
            subs = []
            for gi in range(len(W)):
                sub = idb[:, starts[gi]:starts[gi + 1]]
                subs.append(sub)
                sc += W[gi][sub].sum(axis=1)
            S = sc - sc.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(B), yb] -= 1.0
            g = (P / B).astype(np.float32)
            t += 1
            bc = math.sqrt(1 - 0.999 ** t); ac = 1 - 0.9 ** t
            for gi in range(len(W)):
                sub = subs[gi]
                gr = L2 * W[gi]
                np.add.at(gr, sub.ravel(),
                          np.broadcast_to(g[:, None, :], (B, npos[gi], C)).reshape(-1, C))
                mW[gi] *= 0.9; mW[gi] += 0.1 * gr
                vW[gi] *= 0.999; vW[gi] += 0.001 * gr * gr
                W[gi] -= LR * (mW[gi] / ac) / (np.sqrt(vW[gi] / bc) + 1e-8)
            gb = g.sum(axis=0) + L2 * bias
            mb *= 0.9; mb += 0.1 * gb
            vb *= 0.999; vb += 0.001 * gb * gb
            bias -= LR * (mb / ac) / (np.sqrt(vb / bc) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, C, len(W))
    for gi in range(len(W)):
        out += struct.pack("<2i", npos[gi], BINS[gi]) + W[gi].astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tsf inference: ./infer weights.bin in.rec N
 * Recomputes the per-position features (raw, first diff, second diff, median residual, local range)
 * and sums the trained bin tables. Format: see train.py. Output: one byte (argmax class, first max wins). */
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

static int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static unsigned char med9(const unsigned char *x, int j, int d) {
    unsigned char w[9]; int n = 0;
    for (int t = j - 4; t <= j + 4; t++) {
        int u = t < 0 ? 0 : (t >= d ? d - 1 : t);
        w[n++] = x[u];
    }
    for (int a = 1; a < n; a++) {
        unsigned char v = w[a]; int b = a - 1;
        while (b >= 0 && w[b] > v) { w[b + 1] = w[b]; b--; }
        w[b + 1] = v;
    }
    return w[4];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, C, G;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&G, wb + 12, 4);
    if (magic != 0x54534631 || d != 64 || C < 1 || C > 256 || G != 5) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    static const int exp_npos[5] = {64, 63, 62, 64, 64};
    static const int exp_nbins[5] = {256, 511, 1021, 511, 256};
    const float *T[5]; int npos[5], nbins[5];
    long off = 16, expect = 16 + 4L * C;
    for (int g = 0; g < G; g++) {
        if (off + 8 > nw) { fprintf(stderr, "bad weights\n"); return 3; }
        memcpy(&npos[g], wb + off, 4); memcpy(&nbins[g], wb + off + 4, 4); off += 8;
        if (npos[g] != exp_npos[g] || nbins[g] != exp_nbins[g]) {
            fprintf(stderr, "bad weights group %d\n", g); return 3;
        }
        long bytes = 4L * npos[g] * nbins[g] * C;
        if (bytes / 4 / npos[g] / nbins[g] != C || off + bytes > nw) {
            fprintf(stderr, "bad weights size\n"); return 3;
        }
        T[g] = (const float *)(wb + off);
        off += bytes; expect += 8 + bytes;
    }
    if (off + 4L * C != nw || expect != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(wb + off);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float acc[8];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = bias[c];
        /* group 0: raw byte */
        for (int j = 0; j < npos[0]; j++) {
            const float *t = T[0] + ((long)j * nbins[0] + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        /* group 1: first difference */
        for (int j = 0; j < npos[1]; j++) {
            int v = clampi((int)xi[j + 1] - (int)xi[j], -255, 255) + 255;
            const float *t = T[1] + ((long)j * nbins[1] + v) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        /* group 2: second difference */
        for (int j = 0; j < npos[2]; j++) {
            int v = clampi((int)xi[j + 2] - 2 * (int)xi[j + 1] + (int)xi[j], -510, 510) + 510;
            const float *t = T[2] + ((long)j * nbins[2] + v) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        /* group 3: residual vs 9-sample running median; group 4: local range */
        for (int j = 0; j < npos[3]; j++) {
            unsigned char md = med9(xi, j, d);
            int lo = 255, hi = 0;
            for (int t2 = j - 4; t2 <= j + 4; t2++) {
                int u = t2 < 0 ? 0 : (t2 >= d ? d - 1 : t2);
                if (xi[u] < lo) lo = xi[u];
                if (xi[u] > hi) hi = xi[u];
            }
            int rv = clampi((int)xi[j] - (int)md, -255, 255) + 255;
            const float *t3 = T[3] + ((long)j * nbins[3] + rv) * C;
            const float *t4 = T[4] + ((long)j * nbins[4] + (hi - lo)) * C;
            for (int c = 0; c < C; c++) { acc[c] += t3[c]; acc[c] += t4[c]; }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```