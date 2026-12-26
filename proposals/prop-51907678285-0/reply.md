```hypothesis
Family: label-anomfeat — hand-crafted anomaly features + multinomial logistic head (not a table/tree/knn/ngram family).
The three injected anomaly types (isolated spike, level shift, frequency change) are each nearly linearly separable in
a small feature space: spikes dominate robust residuals vs a moving median; level shifts maximize the between-halves
split mean difference; frequency changes shift the zero-crossing rate and the split of first/second-difference energy
between window halves. 17 features (robust residual top-k, diff stats per half, zero crossings per half, best split
mean diff and its position, log variance ratio) standardized and fed to a softmax classifier should beat the raw-byte
linear table (which must learn these operators implicitly) at far lower inference cost (O(64) doubles, no 64x256
tables). Risk: if dev accuracy <= label-linear's, the features miss the injected patterns' shape and the family fails.
```
```python
"""label-anomfeat: hand-crafted anomaly features + softmax logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features per 64-byte window: robust residual vs moving median (max, min, top-3 |r|, mean|r|, std), first-difference
stats (max|d|, mean|d| per half), max|second diff|, zero crossings of residual per half, best split-point mean
difference of y and its relative position, log variance ratio (second half / first half). Standardized, softmax
trained with full-batch Adam. Weights file: int32 magic 0x46545231, D, C; float64 mu[D], sd[D], W[D][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 1, 1500, 0.1, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract(Y):
    n = 64
    M = np.empty_like(Y)
    for i in range(n):
        lo, hi = max(0, i - 2), min(n, i + 3)
        w = np.sort(Y[:, lo:hi], axis=1)
        M[:, i] = w[:, (hi - lo - 1) // 2]
    R = Y - M
    A = np.abs(R)
    As = np.sort(A, axis=1)
    D = np.diff(Y, axis=1)
    D2 = np.diff(Y, 2, axis=1)
    zc1 = np.sum(R[:, :31] * R[:, 1:32] < 0, axis=1).astype(np.float64)
    zc2 = np.sum(R[:, 32:63] * R[:, 33:] < 0, axis=1).astype(np.float64)
    cs = np.cumsum(Y, axis=1)
    tot = cs[:, -1]
    best = np.full(len(Y), -1.0)
    bpos = np.zeros(len(Y))
    for s in range(8, 57):
        Lm = cs[:, s - 1] / s
        Rm = (tot - cs[:, s - 1]) / (n - s)
        v = np.abs(Lm - Rm)
        upd = v > best
        best = np.where(upd, v, best)
        bpos = np.where(upd, float(s), bpos)
    v1 = Y[:, :32].var(axis=1)
    v2 = Y[:, 32:].var(axis=1)
    vr = np.log((v2 + 1e-6) / (v1 + 1e-6))
    F = [R.max(1), R.min(1), As[:, -1], As[:, -2], As[:, -3], A.mean(1), R.std(1),
         np.abs(D).max(1), np.abs(D[:, :32]).mean(1), np.abs(D[:, 31:]).mean(1),
         np.abs(D2).max(1), zc1, zc2, best, bpos / 64.0, vr]
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Y = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = extract(Y)
    D = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (F - mu) / sd
    W = np.zeros((D, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    nn = len(y)
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        P[np.arange(nn), y] -= 1.0
        gW = Z.T @ P / nn + L2 * W
        gb = P.mean(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x46545231, D, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anomfeat: ./infer weights.bin in.rec N
 * Features per 64-byte window (see train.py), standardized, softmax argmax (first max wins).
 * Weights: int32 magic 0x46545231, D, C; float64 mu[D], sd[D], W[D][C], b[C]. */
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

static void sort5(double *a, int L) { /* insertion sort, ascending */
    for (int i = 1; i < L; i++) {
        double v = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

static int cmpd(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return a < b ? -1 : (a > b ? 1 : 0);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "\x31RT", 3) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, D, C;
    memcpy(&mg, wb, 4); memcpy(&D, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (mg != 0x46545231 || D < 1 || D > 4096 || C < 1 || C > 256 ||
        nw != 12L + 8L * ((long)D + D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 12), *sd = mu + D;
    const double *W = sd + D, *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double Y[64], M[64], R[64], D1[63], D2[62], A[64], As[64], cs[64];
    double F[40], S[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) Y[j] = xi[j] / 255.0 * 8.0 - 4.0;
        for (int j = 0; j < 64; j++) {
            int lo = j - 2 < 0 ? 0 : j - 2, hi = j + 3 > 64 ? 64 : j + 3;
            double w[5]; int L = hi - lo;
            for (int t = 0; t < L; t++) w[t] = Y[lo + t];
            sort5(w, L);
            M[j] = w[(L - 1) / 2];
            R[j] = Y[j] - M[j];
            A[j] = R[j] > 0 ? R[j] : -R[j];
            As[j] = A[j];
            cs[j] = j ? cs[j - 1] + Y[j] : Y[j];
        }
        for (int j = 0; j < 63; j++) { D1[j] = Y[j + 1] - Y[j]; }
        for (int j = 0; j < 62; j++) { D2[j] = Y[j + 2] - 2.0 * Y[j + 1] + Y[j]; }
        qsort(As, 64, sizeof(double), cmpd);
        double mean = cs[63] / 64.0, ars = 0, rs = 0;
        for (int j = 0; j < 64; j++) { ars += A[j]; rs += (R[j] - 0.0) * (R[j] - 0.0); }
        (void)mean;
        int zc1 = 0, zc2 = 0;
        for (int j = 0; j < 31; j++) if (R[j] * R[j + 1] < 0) zc1++;
        for (int j = 32; j < 63; j++) if (R[j] * R[j + 1] < 0) zc2++;
        double best = -1.0, bpos = 0;
        for (int s = 8; s <= 56; s++) {
            double Lm = cs[s - 1] / s;
            double Rm = (cs[63] - cs[s - 1]) / (64 - s);
            double v = Lm - Rm; if (v < 0) v = -v;
            if (v > best) { best = v; bpos = s; }
        }
        double v1 = 0, v2 = 0;
        for (int j = 0; j < 32; j++) v1 += Y[j] * Y[j];
        for (int j = 32; j < 64; j++) v2 += Y[j] * Y[j];
        v1 = v1 / 32.0 - (cs[31] / 32.0) * (cs[31] / 32.0);
        v2 = v2 / 32.0 - ((cs[63] - cs[31]) / 32.0) * ((cs[63] - cs[31]) / 32.0);
        double md1a = 0, md1b = 0, md2 = 0;
        for (int j = 0; j < 32; j++) md1a += D1[j] > 0 ? D1[j] : -D1[j];
        for (int j = 31; j < 63; j++) md1b += D1[j] > 0 ? D1[j] : -D1[j];
        for (int j = 0; j < 62; j++) { double a = D2[j] > 0 ? D2[j] : -D2[j]; if (a > md2) md2 = a; }
        double md1 = 0;
        for (int j = 0; j < 63; j++) { double a = D1[j] > 0 ? D1[j] : -D1[j]; if (a > md1) md1 = a; }
        F[0] = R[0]; F[1] = R[0];
        for (int j = 1; j < 64; j++) { if (R[j] > F[0]) F[0] = R[j]; if (R[j] < F[1]) F[1] = R[j]; }
        F[2] = As[63]; F[3] = As[62]; F[4] = As[61];
        F[5] = ars / 64.0;
        F[6] = rs / 64.0; F[6] = F[6] > 0 ? sqrt(F[6]) : 0; /* std of residual, mean 0 */
        F[7] = md1;
        F[8] = md1a / 32.0;
        F[9] = md1b / 32.0;
        F[10] = md2;
        F[11] = (double)zc1;
        F[12] = (double)zc2;
        F[13] = best;
        F[14] = bpos / 64.0;
        F[15] = log((v2 + 1e-6) / (v1 + 1e-6));
        for (int j = 0; j < D; j++) F[j] = (F[j] - mu[j]) / sd[j];
        for (int c = 0; c < C; c++) S[c] = b[c];
        for (int j = 0; j < D; j++) {
            double f = F[j];
            for (int c = 0; c < C; c++) S[c] += f * W[(long)j * C + c];
        }
        unsigned char bestc = 0;
        for (int c = 1; c < C; c++) if (S[c] > S[bestc]) bestc = (unsigned char)c;
        put_rec(stdout, &bestc, 1);
    }
    return 0;
}
```