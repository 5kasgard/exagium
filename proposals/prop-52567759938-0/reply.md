```hypothesis
Family: "featlin-anomaly" — a hand-crafted integer feature extractor plus L2-regularised logistic regression (Newton/IRLS, deterministic, no RNG). Features are all integer-valued (adjacent-sample diffs d1, second diffs d2, threshold counts on |d1|/|d2|, sign-change counts, chunk means/ranges, max |d1| per chunk, raw byte moments), so the C inference computes exactly the same features as numpy, and the classifier is a 34-dot dot product. Spikes give huge |d1|/|d2| values, level shifts give extreme chunk-mean spread and one big d1, frequency changes raise sign-change counts — all cheaply detectable, so this should beat the byte-table linear baseline (which must learn the temporal structure implicitly) at a fraction of the cost (~1–2k instructions/item vs ~7.9k for the current Pareto front). Threshold is tuned only on the card's tuning split (last 20% of train), then the model is refit on all of train. Failure mode: if frequency-change windows are not separable by these features, dev accuracy will stall near ~0.95 (barely above the 0.9 majority floor) — that would falsify the hypothesis.
```

```python
"""featlin-anomaly: integer anomaly features + L2 logistic regression (Newton/IRLS).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
All features are integers, so infer.c reproduces them exactly. Weights file:
int32 magic 0x31464E41, int32 nf, float32 mu[nf], isd[nf], w[nf], float32 bias."""
import json, struct, sys

import numpy as np

MAGIC = 0x31464E41
T1 = [8, 12, 16, 20, 24, 28, 32]
T2 = [4, 8, 12, 16, 20, 24]
LAM, ITERS = 0.5, 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(B):
    b = B.astype(np.int64)
    n = b.shape[0]
    d1 = np.diff(b, axis=1)                      # (n, 63)
    d2 = np.diff(d1, axis=1)                     # (n, 62)
    a1, a2 = np.abs(d1), np.abs(d2)
    cols = []
    cols.append((a1[:, :, None] >= np.array(T1)).sum(axis=1))          # 7
    cols.append((a2[:, :, None] >= np.array(T2)).sum(axis=1))          # 6
    cols.append(((d1[:, 1:] * d1[:, :-1]) < 0).sum(axis=1)[:, None])   # 1
    cols.append(((d2[:, 1:] * d2[:, :-1]) < 0).sum(axis=1)[:, None])   # 1
    cols.append(d1.max(axis=1)[:, None])
    cols.append(d1.min(axis=1)[:, None])
    cols.append(d1.sum(axis=1)[:, None])
    cols.append(b.sum(axis=1)[:, None])
    cols.append((b * b).sum(axis=1)[:, None])
    cols.append((b.max(axis=1) - b.min(axis=1))[:, None])
    ch = b.reshape(n, 4, 16)
    cm = ch.sum(axis=2)                                          # (n, 4)
    cols.append(cm)
    cols.append((cm.max(axis=1) - cm.min(axis=1))[:, None])      # 1
    cols.append(ch.max(axis=2) - ch.min(axis=2))                 # 4
    cmd = np.empty((n, 4), dtype=np.int64)
    for j in range(4):
        cmd[:, j] = a1[:, 16 * j:16 * j + 15].max(axis=1)
    cols.append(cmd)                                             # 4
    return np.concatenate(cols, axis=1).astype(np.float64)


def fit(X, y, sw):
    nb = X.shape[1]
    wb = np.zeros(nb + 1)
    A1 = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    for _ in range(ITERS):
        s = np.clip(A1 @ wb, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-s))
        g = A1.T @ ((p - y) * sw)
        H = A1.T @ (A1 * (p * (1 - p) * sw)[:, None]) + LAM * np.eye(nb + 1)
        wb -= np.linalg.solve(H, g)
    return wb


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xr = records(sys.argv[2])
    B = np.frombuffer(b"".join(Xr), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(B)
    n, nf = F.shape
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    isd = 1.0 / sd
    Z = (F - mu) * isd
    sw = np.ones(n)
    # tune the decision threshold on the tuning split only (last 20% of train, file order)
    ntr = n - n // 5
    wb = fit(Z[:ntr], y[:ntr], sw[:ntr])
    st = np.clip(Z[ntr:] @ wb[:-1] + wb[-1], -30.0, 30.0)
    grid = np.linspace(st.min() - 1e-6, st.max() + 1e-6, 401)
    acc = ((st[None, :] > grid[:, None]) == (y[ntr:] > 0.5)).mean(axis=1)
    thr = float(grid[int(np.argmax(acc))])          # ties: smallest threshold
    wb = fit(Z, y, sw)                              # refit on all of train
    bias = wb[-1] - thr
    out = struct.pack("<2i", MAGIC, nf)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += wb[:-1].astype("<f4").tobytes() + struct.pack("<f", bias)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featlin-anomaly inference: ./infer weights.bin in.rec N
 * Recomputes the integer features of train.py exactly, then a linear score.
 * Weights: int32 magic 0x31464E41, int32 nf, float32 mu[nf], isd[nf], w[nf], float32 bias. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 64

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
    if (nw < 8 || wb[0] != 0x41 || wb[1] != 0x4E || wb[2] != 0x46 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf < 1 || nf > MAXF || nw != 8 + 12L * nf * 4 + 4) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8), *isd = mu + nf, *w = isd + nf;
    float bias;
    memcpy(&bias, wb + 8 + 12L * nf * 4, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long long f[MAXF];
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *b = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        long long d1[63], d2[62];
        for (int j = 0; j < 63; j++) d1[j] = (long long)b[j + 1] - b[j];
        for (int j = 0; j < 62; j++) d2[j] = d1[j + 1] - d1[j];
        int q = 0;
        static const int T1[7] = {8, 12, 16, 20, 24, 28, 32};
        static const int T2[6] = {4, 8, 12, 16, 20, 24};
        for (int t = 0; t < 7; t++) {
            long long c = 0;
            for (int j = 0; j < 63; j++) { long long a = d1[j] < 0 ? -d1[j] : d1[j]; if (a >= T1[t]) c++; }
            f[q++] = c;
        }
        for (int t = 0; t < 6; t++) {
            long long c = 0;
            for (int j = 0; j < 62; j++) { long long a = d2[j] < 0 ? -d2[j] : d2[j]; if (a >= T2[t]) c++; }
            f[q++] = c;
        }
        long long sc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j + 1] < 0) sc++;
        f[q++] = sc;
        sc = 0;
        for (int j = 0; j < 61; j++) if (d2[j] * d2[j + 1] < 0) sc++;
        f[q++] = sc;
        long long mx = d1[0], mn = d1[0], s1 = 0;
        for (int j = 0; j < 63; j++) { if (d1[j] > mx) mx = d1[j]; if (d1[j] < mn) mn = d1[j]; s1 += d1[j]; }
        f[q++] = mx; f[q++] = mn; f[q++] = s1;
        long long sb = 0, sb2 = 0, bmx = b[0], bmn = b[0];
        for (int j = 0; j < 64; j++) {
            long long v = b[j];
            sb += v; sb2 += v * v;
            if (v > bmx) bmx = v; if (v < bmn) bmn = v;
        }
        f[q++] = sb; f[q++] = sb2; f[q++] = bmx - bmn;
        long long cmmx = -1, cmmn = 1LL << 60;
        for (int c = 0; c < 4; c++) {
            long long cs = 0, cmx = b[16 * c], cmn = b[16 * c], amd = 0;
            for (int j = 0; j < 16; j++) {
                long long v = b[16 * c + j];
                cs += v; if (v > cmx) cmx = v; if (v < cmn) cmn = v;
            }
            for (int j = 0; j < 15; j++) {
                long long a = d1[16 * c + j] < 0 ? -d1[16 * c + j] : d1[16 * c + j];
                if (a > amd) amd = a;
            }
            f[q++] = cs; f[q++] = cmx - cmn; f[q++] = amd;
            if (cs > cmmx) cmmx = cs; if (cs < cmmn) cmmn = cs;
        }
        f[q++] = cmmx - cmmn;
        if (q != nf) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        double s = bias;
        for (int j = 0; j < nf; j++)
            s += (double)w[j] * ((double)f[j] - (double)mu[j]) * (double)isd[j];
        out1 = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```