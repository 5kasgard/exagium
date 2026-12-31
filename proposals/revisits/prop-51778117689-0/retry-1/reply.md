```hypothesis
Family: label-anofeat — handcrafted anomaly features (per-sample raw value, |first difference|, |second difference|, plus 8 aggregate features: half-window and quarter-window mean shifts, half-window |d1|/|d2| energy shifts, max |d1| and |d2|) feeding a multinomial logistic regression trained in train.py.

Why it should do well: all three injected anomaly types map directly onto these features — spikes produce large |d2| at one position, level shifts produce sustained mean-shift and |d1| energy in one half, frequency changes raise |d1|/|d2| energy and shift it between halves. A linear model on these ~200 features should separate the 10% positives far better than a linear model on raw bytes (label-linear must synthesize differences implicitly from positional z-scored tables, which is hard for shift-invariant patterns). Cost per item stays tiny: one pass of O(d) feature computation plus a 200-dot-product linear score.

What would show it does not: if dev accuracy is at or below label-linear's, or if per-item cost is not clearly lower for equal accuracy, the engineered features are not capturing the injected patterns and the family fails its gate.
```

```python
"""label-anofeat: handcrafted anomaly features + logistic regression for 64-byte ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed fixed, single thread)
Features per record: raw x_i, |x_i - x_{i-1}|, |x_i - 2x_{i-1} + x_{i-2}| for i = 0..63 (0-padded at the
left edge), plus 8 aggregates (half/quarter-window mean shifts, half/quarter |d1| and |d2| energy shifts,
max |d1|, max |d2|). Full-batch Adam on standardized features, L2 1e-3, 300 epochs.
Weights file: int32 magic 0x31464E41, d, F, C; float32 mu[F], inv_sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS = 7, 0.05, 1e-3, 300
MAGIC = 0x31464E41  # "ANF1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    Xf = X.astype(np.float64)
    d1 = np.zeros_like(Xf)
    d1[:, 1:] = Xf[:, 1:] - Xf[:, :-1]
    d2 = np.zeros_like(Xf)
    d2[:, 2:] = Xf[:, 2:] - 2.0 * Xf[:, 1:-1] + Xf[:, :-2]
    A = np.empty((X.shape[0], 8), np.float64)
    A[:, 0] = Xf[:, 48:].mean(1) - Xf[:, :16].mean(1)
    A[:, 1] = Xf[:, 32:].mean(1) - Xf[:, :32].mean(1)
    A[:, 2] = np.abs(d1[:, 32:]).mean(1) - np.abs(d1[:, :32]).mean(1)
    A[:, 3] = np.abs(d2[:, 32:]).mean(1) - np.abs(d2[:, :32]).mean(1)
    A[:, 4] = np.abs(d2).max(1)
    A[:, 5] = np.abs(d1).max(1)
    A[:, 6] = np.abs(d1[:, 8:16]).mean(1) - np.abs(d1[:, :8]).mean(1)
    A[:, 7] = Xf[:, 8:16].mean(1) - Xf[:, :8].mean(1)
    return np.hstack([Xf, np.abs(d1), np.abs(d2), A])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = np.hstack([feats(X), np.ones((X.shape[0], 1))])  # trailing bias column
    n, m = F.shape
    F = F[:, :m - 1]
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    W = np.zeros((Z.shape[1], C))
    b = np.zeros(C)
    Y = np.eye(C)[y]
    rng = np.random.default_rng(SEED)  # fixed seed; training itself is deterministic full-batch
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, EPOCHS + 1):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4s3i", b"ANF1", d, Z.shape[1], C)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat infer: ./infer weights.bin in.rec N
 * Recomputes the train.py feature set per 64-byte record, standardizes, linear score, argmax (first wins). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(w, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[3];
    memcpy(hd, w + 4, 12);
    int d = hd[0], F = hd[1], C = hd[2];
    if (d < 2 || C < 1 || C > 256 || F != 3 * d + 8 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(w + 16);
    const float *isd = mu + F;
    const float *W = isd + F;
    const float *bb = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[3 * 64 + 8], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double d1[64], d2[64];
        for (int j = 0; j < d; j++) {
            double v = xi[j];
            double a = j >= 1 ? v - (double)xi[j - 1] : 0.0;
            double b = j >= 2 ? v - 2.0 * (double)xi[j - 1] + (double)xi[j - 2] : 0.0;
            d1[j] = a; d2[j] = b;
            z[j] = (float)v;
            z[d + j] = (float)(a < 0 ? -a : a);
            z[2 * d + j] = (float)(b < 0 ? -b : b);
        }
        double m1 = 0, m2 = 0, m14 = 0, m18 = 0;
        double e1a = 0, e1b = 0, e2a = 0, e2b = 0;
        double maxd1 = 0, maxd2 = 0;
        for (int j = 0; j < d; j++) {
            double ad1 = d1[j] < 0 ? -d1[j] : d1[j];
            double ad2 = d2[j] < 0 ? -d2[j] : d2[j];
            if (ad1 > maxd1) maxd1 = ad1;
            if (ad2 > maxd2) maxd2 = ad2;
            if (j < 32) { e1a += ad1; e2a += ad2; } else { e1b += ad1; e2b += ad2; }
            if (j < 16) m1 += xi[j]; else if (j >= 48) m1 -= xi[j];
            if (j < 32) m2 += xi[j]; else m2 -= xi[j];
            if (j < 8) m18 += ad1; else if (j >= 8 && j < 16) m18 -= ad1;
            if (j < 8) m14 += xi[j]; else if (j >= 8 && j < 16) m14 -= xi[j];
        }
        z[3 * d + 0] = (float)(m1 / 16.0);
        z[3 * d + 1] = (float)(m2 / 32.0);
        z[3 * d + 2] = (float)(e1b / 32.0 - e1a / 32.0);
        z[3 * d + 3] = (float)(e2b / 32.0 - e2a / 32.0);
        z[3 * d + 4] = (float)maxd2;
        z[3 * d + 5] = (float)maxd1;
        z[3 * d + 6] = (float)(m18 / 8.0);
        z[3 * d + 7] = (float)(m14 / 8.0);
        for (int c = 0; c < C; c++) sc[c] = bb[c];
        for (int f = 0; f < F; f++) {
            float v = (z[f] - mu[f]) * isd[f];
            if (v == 0.0f) continue;
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) sc[c] += v * wf[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```