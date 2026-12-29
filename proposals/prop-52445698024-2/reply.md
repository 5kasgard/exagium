```hypothesis
Family: label-diffslope — a logistic model over first- and second-difference lookup tables (per position × 64 clipped diff bins) plus 5 cheap shape scalars (level, spread, max |first diff|, half-window mean shift, diff activity, lag-1 diff autocorrelation). Rationale: all three injected anomalies are discontinuities in the sample sequence — spikes and level shifts produce large first/second differences at fixed positions, frequency changes raise diff activity and drive the lag-1 diff autocorrelation negative. Position-resolved diff tables are far lower dimensional (63×64 + 61×64) than full per-byte value tables, so training is well-conditioned full-batch logistic regression (deterministic, no RNG) and inference needs ~125 table lookups plus ~200 integer ops — cheaper per item than label-linear's 64 value-table lookups with 256-entry rows. Full-batch Adam on precomputed integer-binned features makes train.py short, deterministic, and fast. What would show it fails: dev accuracy at or below the majority floor / clearly below label-linear (e.g. <0.95), meaning frequency changes are invisible to diff statistics; then the scalar features or bins would need to be rethought.
```

```python
"""label-diffslope: logistic regression over position-resolved first/second-difference
lookup tables plus cheap shape scalars, for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: full batch, no RNG)
Weights format: int32 magic 0x53445031, nd (63), nb (64), ns (5);
float32 Wd[nd][nb], Ws[nd-1][nb], b, mu[ns], sd[ns], w[ns].
Feature per window: d[j]=x[j+1]-x[j] clipped to [-32,31] -> bin d+32; s[j]=d[j+1]-d[j] same binning;
scalars (byte units): mean, std, max|d|, mean(x[32:])-mean(x[:32]), mean|d|, lag-1 diff autocorr.
"""
import json, struct, sys

import numpy as np

ND, NB, NS = 63, 64, 5
LR, EPOCHS, L2 = 0.05, 400, 1e-3
CLIP_LO, CLIP_OFF = 32, 32  # bin = clip(diff, -32, 31) + 32


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    Xi = X.astype(np.int32)
    d = np.diff(Xi, axis=1)                      # n x 63
    s = np.diff(d, axis=1)                       # n x 61
    bd = np.clip(d, -CLIP_OFF, CLIP_OFF - 1) + CLIP_OFF
    bs = np.clip(s, -CLIP_OFF, CLIP_OFF - 1) + CLIP_OFF
    mean = Xi.mean(1)
    std = Xi.std(1)
    maxad = np.abs(d).max(1).astype(np.float64)
    half = Xi[:, 32:].mean(1) - Xi[:, :32].mean(1)
    mad = np.abs(d).mean(1)
    ss = (d * d).sum(1).astype(np.float64)
    ds = (d[:, :-1] * d[:, 1:]).sum(1).astype(np.float64)
    r = np.where(ss > 0, ds / np.maximum(ss, 1e-9), 0.0)
    return bd.astype(np.int64), bs.astype(np.int64), np.stack([mean, std, maxad, half, mad, r], 1)[:, :NS]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == ND + 1
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    bd, bs, F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd = np.maximum(sd, 1e-9)
    Z = (F - mu) / sd
    rid = np.arange(n)[:, None]
    p = max(y.mean(), 1e-6)
    b = math_b = float(np.log(p / (1.0 - p)))
    Wd = np.zeros((ND, NB)); Ws = np.zeros((ND - 1, NB)); w = np.zeros(NS)
    m = [(np.zeros_like(a), np.zeros_like(a)) for a in (Wd, Ws, w)]
    b_m = b_v = 0.0
    for t in range(1, EPOCHS + 1):
        logits = b + Wd[rid, bd].sum(1) + Ws[rid, bs].sum(1) + Z @ w
        gZ = 1.0 / (1.0 + np.exp(-logits)) - y        # n
        gWd = np.zeros_like(Wd); np.add.at(gWd, (rid, bd), gZ[:, None])
        gWs = np.zeros_like(Ws); np.add.at(gWs, (rid, bs), gZ[:, None])
        gw = Z.T @ gZ
        gb = gZ.sum()
        for arr, g, st, l2 in ((Wd, gWd, m[0], L2), (Ws, gWs, m[1], L2)):
            gg = g / n + l2 * arr
            st[0] *= 0.9; st[0] += 0.1 * gg
            st[1] *= 0.999; st[1] += 0.001 * gg * gg
            arr -= LR * (st[0] / (1 - 0.9 ** t)) / (np.sqrt(st[1] / (1 - 0.999 ** t)) + 1e-8)
        gg = gw / n
        m[2][0] *= 0.9; m[2][0] += 0.1 * gg
        m[2][1] *= 0.999; m[2][1] += 0.001 * gg * gg
        w -= LR * (m[2][0] / (1 - 0.9 ** t)) / (np.sqrt(m[2][1] / (1 - 0.999 ** t)) + 1e-8)
        gb /= n
        b_m = 0.9 * b_m + 0.1 * gb; b_v = 0.999 * b_v + 0.001 * gb * gb
        b -= LR * (b_m / (1 - 0.9 ** t)) / (np.sqrt(b_v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x53445031, ND, NB, NS)
    out += Wd.astype("<f4").tobytes() + Ws.astype("<f4").tobytes()
    out += struct.pack("<f", b) + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-diffslope inference: ./infer weights.bin in.rec N
 * Reads N records of exactly 64 bytes; writes N one-byte class labels.
 * Weights: magic 0x53445031, nd, nb, ns; float32 Wd[nd][nb], Ws[nd-1][nb], b, mu[ns], sd[ns], w[ns]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static int bin(int v) {
    if (v < -32) v = -32;
    if (v > 31) v = 31;
    return v + 32;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "SDP1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nd, nb, ns;
    memcpy(&nd, wb + 4, 4); memcpy(&nb, wb + 8, 4); memcpy(&ns, wb + 12, 4);
    if (nd != 63 || nb != 64 || ns != 5) { fprintf(stderr, "bad weights header\n"); return 3; }
    long ntab = (long)nd * nb + (long)(nd - 1) * nb;
    long expect = 16 + 4L * (ntab + 1 + 3L * ns);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *Wd = (const float *)(wb + 16);
    const float *Ws = Wd + (long)nd * nb;
    const float *b = Ws + (long)(nd - 1) * nb;
    const float *mu = b + 1, *sd = mu + ns, *w = sd + ns;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int d[63], bd[63], bs[61];
        for (int j = 0; j < 63; j++) { d[j] = (int)xi[j + 1] - (int)xi[j]; bd[j] = bin(d[j]); }
        for (int j = 0; j < 61; j++) bs[j] = bin(d[j + 1] - d[j]);
        double sum = 0, sumsq = 0;
        for (int j = 0; j < 64; j++) { double v = xi[j]; sum += v; sumsq += v * v; }
        double mean = sum / 64.0;
        double f[5];
        f[0] = mean;
        f[1] = sumsq / 64.0 - mean * mean;
        double mx = 0, mad = 0;
        for (int j = 0; j < 63; j++) { double a = d[j] < 0 ? -d[j] : d[j]; if (a > mx) mx = a; mad += a; }
        f[2] = mx; f[3] = mad;
        double s2 = 0;
        for (int j = 32; j < 64; j++) s2 += xi[j];
        f[4] = s2 / 32.0 - sum / 64.0;
        /* lag-1 diff autocorrelation: rebuild f[4] as mean|d| then r */
        f[4] = mad / 63.0;
        double ss = 0, ds = 0;
        for (int j = 0; j < 63; j++) ss += (double)d[j] * d[j];
        for (int j = 0; j < 62; j++) ds += (double)d[j] * d[j + 1];
        double r = ss > 0 ? ds / ss : 0.0;
        double score = (double)b[0];
        for (int j = 0; j < 63; j++) score += Wd[(long)j * 64 + bd[j]];
        for (int j = 0; j < 61; j++) score += Ws[(long)j * 64 + bs[j]];
        double sc[6] = {f[0], f[1], f[2], f[3], f[4], r};
        for (int c = 0; c < 5; c++) score += (double)w[c] * ((sc[c] - (double)mu[c]) / (double)sd[c]);
        out = score > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```