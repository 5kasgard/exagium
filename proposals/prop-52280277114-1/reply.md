```hypothesis
Family: label-resid (detrended-residual feature model). Each 64-sample window is decoded to floats, smoothed with a
5-tap moving average, and the residual r = y - smooth is summarized into ~24 hand-built features: residual moments
and extremes, per-segment mean residuals (catches spikes), quarter means vs global mean (catches level shifts),
half-window zero-crossing rates of the detrended signal and their difference (catches frequency changes), and
per-half residual energy/extremes. A standardized logistic regression (Adam, seed 1) is trained on these features.
Rationale: all three injected anomaly types (spike, level shift, frequency change) produce large, structured departures
in these statistics, while the sinusoid background cancels in the residuals; a linear model on ~24 standardized
features should separate the classes far better than 64 per-byte z-scored inputs fed to label-linear, and inference is
O(64) adds — comparable or cheaper per item. Falsification: if dev accuracy of this family does not exceed the
label-linear dev accuracy (or match it at clearly lower ns/item), the feature set is missing the anomaly signal and
the family should be dropped.
```
```python
"""label-resid: detrended-residual features + standardized logistic regression for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte window: decode y = x/255*8-4; 5-tap moving average s_j; residual r = y - s.
f0 mean(r) f1 std(r) f2 mean|r| f3 max(r) f4 min(r) f5 max|r|; f6..f13 mean r per 8-segment;
f14..f17 quarter mean(y) - global mean; f18/f19 zero crossings of y-mean per half; f20 difference;
f21 mean|r| second half - first half; f22/f23 max|r| per half.
Weights: int32 magic 0x52455331, int32 nf, float32 mean[nf], sd[nf], w[nf], b."""
import json, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-4, 400


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n, d = X.shape
    y = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    pad = np.zeros((n, d + 4), np.float64)
    pad[:, 2:2 + d] = y
    s = np.zeros((n, d), np.float64)
    for off in range(-2, 3):
        s += pad[:, 2 + off:2 + off + d] * (1.0 - (abs(off) / 5.0))
    s /= (5.0 - 1.0 * 2 * 0 + 0)  # placeholder, replaced below
    # proper normalization: sum of weights = sum over off of (1 - |off|/5) = 5 - 6/5 = 3.8
    s /= 3.8
    r = y - s
    m = np.zeros((n, 24), np.float64)
    m[:, 0] = r.mean(1)
    m[:, 1] = r.std(1)
    ar = np.abs(r)
    m[:, 2] = ar.mean(1)
    m[:, 3] = r.max(1)
    m[:, 4] = r.min(1)
    m[:, 5] = ar.max(1)
    for k in range(8):
        m[:, 6 + k] = r[:, k * 8:(k + 1) * 8].mean(1)
    gm = y.mean(1, keepdims=True)
    for k in range(4):
        m[:, 14 + k] = y[:, k * 16:(k + 1) * 16].mean(1) - gm[:, 0]
    yc = y - gm
    for k, sl in enumerate([(slice(0, 32)), (slice(32, 64))]):
        pos = yc[:, sl] > 0
        m[:, 18 + k] = (pos[:, 1:] != pos[:, :-1]).sum(1)
    m[:, 20] = m[:, 19] - m[:, 18]
    m[:, 21] = ar[:, 32:].mean(1) - ar[:, :32].mean(1)
    m[:, 22] = ar[:, :32].max(1)
    m[:, 23] = ar[:, 32:].max(1)
    return m


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    yl = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    M = feats(X)
    n, nf = M.shape
    mu = M.mean(0)
    sd = M.std(0); sd[sd == 0] = 1.0
    Z = ((M - mu) / sd).astype(np.float64)
    rng = np.random.default_rng(SEED)
    W = np.zeros((nf, C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[yl]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, 64):
            idx = order[st:st + 64]
            z, yy = Z[idx], Y[idx]
            S = z @ W + b
            S = S - S.max(1, keepdims=True)
            P = np.exp(S); P /= P.sum(1, keepdims=True)
            G = (P - yy) / len(idx)
            gW = z.T @ G + L2 * W
            gb = G.sum(0)
            t += 1
            for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<ii", 0x52455331, nf)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-resid: ./infer weights.bin in.rec N — detrended-residual features + linear scores.
 * Weights: int32 magic 0x52455331, int32 nf, float64 mean[nf], sd[nf], w[nf*C], b[C]. Output: 1 byte class. */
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

#define D 64

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x45 || wb[3] != 0x52) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf < 1 || nf > 65536 || nw != 8L + 8L * (3L * nf + (long)nf * 2 + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    /* layout: 8 bytes header, then float64 arrays mean[nf], sd[nf], w[nf], b[2] -> sizes 8*nf,8*nf,16*nf,16 */
    if (nw != 8 + 8L * nf + 8L * nf + 16L * nf + 16) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8);
    const double *sd = mu + nf;
    const double *W = sd + nf;          /* w[c*nf + f] */
    const double *bb = W + 2L * nf;     /* 2 classes */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double y[D], s[D], r[D], f[24];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        const unsigned char *xi = x + pos + 4; pos += 4 + k;
        double gm = 0.0;
        for (int j = 0; j < D; j++) { y[j] = xi[j] / 255.0 * 8.0 - 4.0; gm += y[j]; }
        gm /= D;
        for (int j = 0; j < D; j++) {
            double acc = 0.0, wsum = 0.0;
            for (int off = -2; off <= 2; off++) {
                int jj = j + off;
                if (jj < 0) jj = 0;
                if (jj >= D) jj = D - 1;
                double w = 1.0 - (off < 0 ? -off : off) / 5.0;
                acc += y[jj] * w; wsum += w;
            }
            s[j] = acc / wsum;
            r[j] = y[j] - s[j];
        }
        double m0 = 0, m1 = 0, m2 = 0, mx = r[0], mn = r[0], amx = 0;
        for (int j = 0; j < D; j++) {
            m0 += r[j]; m2 += r[j] * r[j];
            double a = r[j] < 0 ? -r[j] : r[j];
            m1 += a; if (a > amx) amx = a;
            if (r[j] > mx) mx = r[j];
            if (r[j] < mn) mn = r[j];
        }
        m0 /= D; m1 /= D;
        m2 = m2 / D - m0 * m0; if (m2 < 0) m2 = 0;
        f[0] = m0; f[1] = m2; f[2] = m1; f[3] = mx; f[4] = mn; f[5] = amx;
        for (int q = 0; q < 8; q++) {
            double a = 0;
            for (int j = q * 8; j < (q + 1) * 8; j++) a += r[j];
            f[6 + q] = a / 8.0;
        }
        for (int q = 0; q < 4; q++) {
            double a = 0;
            for (int j = q * 16; j < (q + 1) * 16; j++) a += y[j];
            f[14 + q] = a / 16.0 - gm;
        }
        int prev0 = y[0] > gm, prev1 = y[32] > gm;
        int z0 = 0, z1 = 0;
        for (int j = 1; j < 32; j++) { int p = y[j] > gm; if (p != prev0) z0++; prev0 = p; }
        for (int j = 33; j < 64; j++) { int p = y[j] > gm; if (p != prev1) z1++; prev1 = p; }
        f[18] = z0; f[19] = z1; f[20] = (double)z1 - z0;
        double e0 = 0, e1 = 0, h0 = 0, h1 = 0;
        for (int j = 0; j < 32; j++) {
            double a = r[j] < 0 ? -r[j] : r[j];
            e0 += a; if (a > h0) h0 = a;
        }
        for (int j = 32; j < 64; j++) {
            double a = r[j] < 0 ? -r[j] : r[j];
            e1 += a; if (a > h1) h1 = a;
        }
        f[21] = e1 / 32.0 - e0 / 32.0; f[22] = h0; f[23] = h1;
        double sc[2] = {bb[0], bb[1]};
        for (int j = 0; j < nf && j < 24; j++) {
            double z = (f[j] - mu[j]) / sd[j];
            sc[0] += W[0 * (long)nf + j] * z;
            sc[1] += W[1 * (long)nf + j] * z;
        }
        best = sc[1] > sc[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```