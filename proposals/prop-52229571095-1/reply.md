```hypothesis
Family: label-ftr (handcrafted anomaly features + softmax regression). The three injected anomalies are structured local events: spikes make one sample jump ±8 sd from its neighbours (large second difference), level shifts create a mean jump (large segment-mean spread), frequency changes alter curvature and zero-crossing rates per half. A linear model on raw z-scored bytes (label-linear) must learn these shapes from scratch; a fixed feature bank exposes them directly, so a small logistic head should separate the classes almost perfectly at ~100 arithmetic ops per item. Result that shows it does not: dev accuracy at or below label-linear's (≈ majority + a few points), meaning the generated anomalies are not captured by these statistics.
```
```python
"""label-ftr: fixed anomaly feature bank + softmax regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG, single thread)
Features (physical units v = b*8/255 - 4): mean, std, max|2nd diff|, mean|2nd diff|, max|1st diff|,
mean|1st diff|, segment-mean spread (4x16), zero crossings per half (around row mean), max|2nd diff|
per half, 1st-diff max half difference, max within-segment range. Standardized; logistic head with
class weighting. Weights: magic 0x31525446, int32 nf, int32 C, f32 mu[nf], inv_sd[nf], W[nf][C], b[C]."""
import json, struct, sys

import numpy as np

LR, ITERS, L2, WPOS = 0.1, 3000, 1e-3, 3.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(x):
    n = x.shape[0]
    d1 = np.abs(np.diff(x, axis=1))
    r2 = np.abs(x[:, 1:-1] - 0.5 * (x[:, :-2] + x[:, 2:]))
    seg = x.reshape(n, 4, 16)
    segm = seg.mean(2)
    m = x.mean(1, keepdims=True)
    zc = []
    for h in (0, 32):
        a = x[:, h:h + 32] - m
        zc.append(((a[:, 1:] * a[:, :-1]) < 0).sum(1).astype(np.float64))
    srange = (seg.max(2) - seg.min(2)).max(1)
    return np.stack([
        x.mean(1), x.std(1),
        r2.max(1), r2.mean(1),
        d1.max(1), d1.mean(1),
        segm.max(1) - segm.min(1),
        zc[0], zc[1],
        r2[:, :31].max(1), r2[:, 31:].max(1),
        d1[:, 32:].max(1) - d1[:, :32].max(1),
        srange,
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = features(x)
    nf = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    inv = 1.0 / np.where(sd == 0, 1.0, sd)
    Z = (F - mu) * inv
    W = np.zeros((nf, C))
    b = np.zeros(C)
    sw = np.where(y == 1, WPOS, 1.0)
    sw /= sw.sum()
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        P[np.arange(len(y)), y] -= 1.0
        gW = (Z.T @ (P * sw[:, None])) + L2 * W
        gb = (P * sw[:, None]).sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = (struct.pack("<Iii", 0x31525446, nf, C)
           + mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
           + W.astype("<f4").tobytes() + b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-ftr: ./infer weights.bin in.rec N — computes the same 13 features as train.py
 * (double precision, -ffp-contract=off), standardizes, argmax over C classes. */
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

#define NF 13

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    int32_t nf = 0, C = 0;
    if (nw < 12 || magic != 0x31525446u) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (nf != NF || C < 1 || C > 256 ||
        nw != 12 + 4L * (2 * nf + (long)nf * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *inv = mu + nf,
                *W = inv + nf, *b = W + (long)nf * C;
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double x[64], m = 0.0;
        for (int j = 0; j < 64; j++) { x[j] = xi[j] * (8.0 / 255.0) - 4.0; m += x[j] / 64.0; }
        double var = 0.0;
        for (int j = 0; j < 64; j++) var += (x[j] - m) * (x[j] - m) / 64.0;
        double sd = var > 0 ? sqrt(var) : 0.0;
        double mr2a = 0, mr2b = 0, sr2 = 0, md1a = 0, md1b = 0, sd1 = 0;
        for (int j = 0; j < 63; j++) {
            double a = x[j + 1] - x[j]; if (a < 0) a = -a;
            sd1 += a; if (a > sd1 > 0 ? 0 : 0, a > ((j < 32) ? md1a : md1b)) { if (j < 32) md1a = a; else md1b = a; }
        }
        sd1 /= 63.0;
        for (int j = 1; j < 63; j++) {
            double r = x[j] - 0.5 * (x[j - 1] + x[j + 1]); if (r < 0) r = -r;
            sr2 += r;
            if (j <= 31) { if (r > mr2a) mr2a = r; }
            else if (r > mr2b) mr2b = r;
        }
        sr2 /= 62.0;
        double segmin = 1e30, segmax = -1e30, smean[4], srange = 0;
        for (int s4 = 0; s4 < 4; s4++) {
            double mn = 1e30, mx = -1e30, sm = 0;
            for (int j = 0; j < 16; j++) {
                double v = x[s4 * 16 + j];
                if (v < mn) mn = v; if (v > mx) mx = v; sm += v / 16.0;
            }
            smean[s4] = sm;
            if (mx - mn > srange) srange = mx - mn;
            if (sm < segmin) segmin = sm; if (sm > segmax) segmax = sm;
        }
        double zc[2] = {0, 0};
        for (int h = 0; h < 2; h++)
            for (int j = h * 32; j < h * 32 + 31; j++)
                if ((x[j] - m) * (x[j + 1] - m) < 0) zc[h] += 1.0;
        double fd = md1b - md1a;
        double fv[NF] = {m, sd, mr2a > mr2b ? mr2a : mr2b, sr2, md1a > md1b ? md1a : md1b, sd1,
                         segmax - segmin, zc[0], zc[1], mr2a, mr2b, fd, srange};
        for (int q = 0; q < NF; q++) f[q] = ((double)mu[q] == 0 && 0) ? 0 : (fv[q] - (double)mu[q]) * (double)inv[q];
        for (int c = 0; c < C; c++) {
            double z = (double)b[c];
            for (int q = 0; q < NF; q++) z += f[q] * (double)W[q * C + c];
            s[c] = z;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char rec[1] = {best};
        unsigned char h4[4] = {1, 0, 0, 0};
        fwrite(h4, 1, 4, stdout); fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```