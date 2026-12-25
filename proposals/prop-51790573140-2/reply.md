```hypothesis
Family: label-featlog — hand-crafted signal features + linear classifier for fixed-length anomaly windows.
Anomaly types (spike, level shift, frequency change) are better exposed by cheap deterministic features than by raw
bytes: (a) decoded samples, (b) second-order residuals (spikes break local smoothness of a noisy sinusoid),
(c) half-window mean shifts (level shift), (d) lag-1..8 autocorrelations and high/low-frequency energy ratio
(frequency change). A linear model on 143 such features should beat label-linear's linear model on 64 raw z-scored
bytes, at similar or lower per-item cost (one dot product). If dev accuracy is <= label-linear's, the added
features are not informative and the family fails.
```
```python
"""label-featlog: hand-crafted features + logistic regression for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (per record): 64 decoded samples, 64 second-order residuals, 15 global stats.
Weights: int32 magic 0x46545231, F, C; float32 mu[F], inv_sd[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46545231


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, 64) uint8 -> float64 feature matrix
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = V.shape
    R = np.empty_like(V)
    R[:, 0] = V[:, 0] - V[:, 1]
    R[:, d - 1] = V[:, d - 1] - V[:, d - 2]
    R[:, 1:d - 1] = V[:, 1:d - 1] - 0.5 * (V[:, :d - 2] + V[:, 2:])
    m = V.mean(axis=1, keepdims=True)
    sd = V.std(axis=1, keepdims=True)
    sdp = np.where(sd > 1e-12, sd, 1.0)
    G = []
    for k in (8, 16, 32):
        G.append((V[:, d - k:] - V[:, :d - k]).mean(axis=1) / sdp[:, 0])
    Zc = (V - m) / sdp
    for lag in range(1, 9):
        G.append((Zc[:, :d - lag] * Zc[:, lag:]).mean(axis=1))
    ar = np.abs(R)
    G.append(ar.max(axis=1))
    G.append(ar.mean(axis=1))
    G.append(np.sqrt((R ** 2).mean(axis=1)))
    G.append((R ** 2).sum(axis=1) / (np.maximum((V - m) ** 2, 1e-12).sum(axis=1)))
    return np.concatenate([V, R] + [g[:, None] for g in G], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    state = [(np.zeros_like(W), np.zeros_like(W)), (np.zeros_like(b), np.zeros_like(b))]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip([W, b], grads)):
                mst, vst = state[i]
                mst *= 0.9; mst += 0.1 * gr
                vst *= 0.999; vst += 0.001 * gr * gr
                p -= LR * (mst / (1 - 0.9 ** t)) / (np.sqrt(vst / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, k, C)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featlog: ./infer weights.bin in.rec N
 * Features must match train.py exactly: 64 decoded samples, 64 residuals, 15 globals (F in header).
 * Weights: int32 magic 0x46545231, F, C; float32 mu[F], inv_sd[F], W[F][C], b[C]. Output: 1 byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x46545231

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

#define D 64
#define NG 15

static void extract(const unsigned char *xi, double *F) {
    double V[D], R[D], m = 0, sd = 0;
    for (int j = 0; j < D; j++) V[j] = xi[j] * (8.0 / 255.0) - 4.0;
    R[0] = V[0] - V[1];
    R[D - 1] = V[D - 1] - V[D - 2];
    for (int j = 1; j < D - 1; j++) R[j] = V[j] - 0.5 * (V[j - 1] + V[j + 1]);
    for (int j = 0; j < D; j++) m += V[j];
    m /= D;
    for (int j = 0; j < D; j++) sd += (V[j] - m) * (V[j] - m);
    sd /= D;
    sd = sqrt(sd);
    if (sd < 1e-12) sd = 1e-12;
    double sdp = sd;
    for (int j = 0; j < D; j++) F[j] = V[j];
    for (int j = 0; j < D; j++) F[D + j] = R[j];
    double *G = F + 2 * D;
    int g = 0;
    int ks[3] = {8, 16, 32};
    for (int i = 0; i < 3; i++) {
        int k = ks[i], s = 0;
        for (int j = D - k; j < D; j++) s += V[j];
        for (int j = 0; j < D - k; j++) s -= V[j];
        G[g++] = (double)s / (D - k) / sdp;
    }
    for (int lag = 1; lag <= 8; lag++) {
        double acc = 0;
        for (int j = 0; j < D - lag; j++)
            acc += ((V[j] - m) / sdp) * ((V[j + lag] - m) / sdp);
        G[g++] = acc / (D - lag);
    }
    double mx = 0, ma = 0, mr2 = 0, ve = 0;
    for (int j = 0; j < D; j++) {
        double a = fabs(R[j]);
        if (a > mx) mx = a;
        ma += a;
        mr2 += R[j] * R[j];
        double dv = V[j] - m;
        if (dv * dv > 1e-12) ve += dv * dv; else ve += 1e-12;
    }
    G[g++] = mx;
    G[g++] = ma / D;
    G[g++] = sqrt(mr2 / D);
    G[g++] = mr2 / ve;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F, C;
    memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (F != 2 * D + NG || C < 1 || C > 256 ||
        nw != 12L + 4L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *isd = mu + F;
    const float *W = isd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat[2 * D + NG];
    double sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        extract(xi, feat);
        double best = -1e300;
        unsigned char bc = 0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++)
                s += (feat[j] - (double)mu[j]) * (double)isd[j] * (double)W[(long)j * C + c];
            sc[c] = s;
            if (c == 0 || s > best) { best = s; bc = (unsigned char)c; }
        }
        put_rec(stdout, &bc, 1);
    }
    return 0;
}
```