```hypothesis
Family: label-sigfeat — a physics-informed feature detector. Instead of learning on raw bytes, train.py
extracts 8 deterministic per-window statistics chosen for the three anomaly types: max |first diff| and
max |second diff| (spikes), max split-point mean difference (level shifts), fraction of energy outside the
dominant DFT bin plus max deviation from a 7-tap moving average (frequency changes / broadband events),
plus std, kurtosis and mean |first diff|. A small ReLU MLP on the standardized features is trained with
deterministic Adam. infer.c recomputes the same features in C (double precision) and runs the forward pass.
This should beat label-linear, whose per-byte lookup tables cannot express order/spectral structure cheaply;
only ~10^4 weights and ~2k ops per item also keep cost low. A negative result: if dev accuracy of the
feature MLP is <= label-linear's, the card's anomalies are not separable by these statistics.
```

```python
"""label-sigfeat: signal-statistics features + small MLP for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (float64): max|d1|, max|d2|, std, max split-mean diff, non-dominant-bin DFT energy fraction,
max |v - 7-tap moving average|, kurtosis, mean|d1|. Standardized; H=16 ReLU; Adam full-batch, seed 1.
Weights format: int32 magic 0x53463131, nF, H, C; float32 mu[nF], isd[nF], W1[H*nF], b1[H], W2[C*H], b2[C].
"""
import json, struct, sys
import numpy as np

SEED, H, ITERS, LR, L2 = 1, 16, 600, 0.02, 1e-4
NF = 8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = V.shape
    d1 = np.abs(np.diff(V, axis=1))
    f = np.empty((n, NF))
    f[:, 0] = d1.max(1)
    f[:, 1] = np.abs(V[:, 2:] - 2.0 * V[:, 1:-1] + V[:, :-2]).max(1)
    f[:, 2] = V.std(1)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(V, axis=1)], axis=1)
    tot = cs[:, d]
    ss = np.arange(8, d - 7)
    pre = cs[:, ss - 1] / ss
    suf = (tot[:, None] - cs[:, ss - 1]) / (d - ss)
    f[:, 3] = np.abs(pre - suf).max(1)
    t = np.arange(d)
    E = (V ** 2).sum(1)
    P = np.zeros((n, 16))
    for k in range(1, 17):
        c = np.cos(2.0 * np.pi * k * t / d)
        s = np.sin(2.0 * np.pi * k * t / d)
        P[:, k - 1] = (V @ c) ** 2 + (V @ s) ** 2
    f[:, 4] = (E - P.max(1)) / np.maximum(E, 1e-12)
    idx = np.arange(d)
    lo = np.maximum(0, idx - 3)
    hi = np.minimum(d - 1, idx + 3)
    cnt = (hi - lo + 1).astype(np.float64)
    ma = (cs[:, hi + 1] - cs[:, lo]) / cnt
    f[:, 5] = np.abs(V - ma).max(1)
    mu = V.mean(1, keepdims=True)
    var = ((V - mu) ** 2).mean(1)
    m4 = ((V - mu) ** 4).mean(1)
    f[:, 6] = m4 / (var ** 2 + 1e-12)
    f[:, 7] = d1.mean(1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n = F.shape[0]
    mu = F.mean(0)
    sd = F.std(0)
    isd = 1.0 / np.where(sd > 1e-12, sd, 1.0)
    Z = ((F - mu) * isd).astype(np.float64)
    rng = np.random.default_rng(SEED)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W1 = rng.normal(0, np.sqrt(2.0 / NF), (NF, H))
    b1 = np.zeros(H)
    W2 = rng.normal(0, np.sqrt(2.0 / H), (H, C))
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(ITERS):
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        S = h @ W2 + b2
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gh = (G @ W2.T) * (a > 0)
        grads = [Z.T @ gh + L2 * W1, gh.sum(0), h.T @ G + L2 * W2, G.sum(0)]
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x53463131, NF, H, C)
    out += mu.astype("<f8").astype("<f4").tobytes()
    out += isd.astype("<f8").astype("<f4").tobytes()
    out += W1.astype("<f4").T.tobytes()   # W1[H*nF], row-major H x nF
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").T.tobytes()   # W2[C*H], row-major C x H
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Recomputes the 8 signal features in C, then an MLP forward pass; writes one class byte per item.
 * Weights format (see train.py): int32 magic 0x53463131, nF, H, C; float32 mu[nF], isd[nF],
 * W1[H*nF] (H rows), b1[H], W2[C*H] (C rows), b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 8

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

static void features(const unsigned char *x, int d, double *f) {
    double V[256];
    for (int i = 0; i < d; i++) V[i] = x[i] * (8.0 / 255.0) - 4.0;
    double d1m = 0.0, d1s = 0.0, d2m = 0.0;
    for (int i = 0; i + 1 < d; i++) {
        double a = fabs(V[i + 1] - V[i]);
        d1s += a;
        if (a > d1m) d1m = a;
    }
    for (int i = 0; i + 2 < d; i++) {
        double a = fabs(V[i + 2] - 2.0 * V[i + 1] + V[i]);
        if (a > d2m) d2m = a;
    }
    f[0] = d1m;
    f[1] = d2m;
    double mu = 0.0;
    for (int i = 0; i < d; i++) mu += V[i];
    mu /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) var += (V[i] - mu) * (V[i] - mu);
    var /= d;
    f[2] = sqrt(var);
    double cs[257];
    cs[0] = 0.0;
    for (int i = 0; i < d; i++) cs[i + 1] = cs[i] + V[i];
    double tot = cs[d], split = 0.0;
    for (int s = 8; s <= d - 8; s++) {
        double a = fabs(cs[s - 1] / s - (tot - cs[s - 1]) / (d - s));
        if (a > split) split = a;
    }
    f[3] = split;
    double E = 0.0, Pmax = 0.0;
    for (int i = 0; i < d; i++) E += V[i] * V[i];
    for (int k = 1; k <= 16; k++) {
        double c = 0.0, s = 0.0;
        for (int i = 0; i < d; i++) {
            double ph = 2.0 * M_PI * k * i / d;
            c += V[i] * cos(ph);
            s += V[i] * sin(ph);
        }
        double P = c * c + s * s;
        if (P > Pmax) Pmax = P;
    }
    f[4] = (E - Pmax) / (E > 1e-12 ? E : 1e-12);
    double mares = 0.0;
    for (int i = 0; i < d; i++) {
        int lo = i - 3 < 0 ? 0 : i - 3, hi = i + 3 > d - 1 ? d - 1 : i + 3;
        double m = (cs[hi + 1] - cs[lo]) / (hi - lo + 1);
        double a = fabs(V[i] - m);
        if (a > mares) mares = a;
    }
    f[5] = mares;
    double m2 = var, m4 = 0.0;
    for (int i = 0; i < d; i++) { double u = V[i] - mu; m4 += u * u * u * u; }
    m4 /= d;
    f[6] = m4 / (m2 * m2 + 1e-12);
    f[7] = d1s / (d > 1 ? d - 1 : 1);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, nF, H, C;
    memcpy(&mg, wb, 4); memcpy(&nF, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (mg != 0x53463131 || nF != NF || H < 1 || H > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2 * nF + (long)H * nF + H + (long)C * H + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *isd = mu + nF;
    const float *W1 = isd + nF;
    const float *b1 = W1 + (long)H * nF;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)C * H;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * NF);
    double *a = malloc(sizeof(double) * H), *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(x + pos + 4, (int)k, f);
        pos += 4 + k;
        for (int h = 0; h < H; h++) {
            double v = b1[h];
            for (int j = 0; j < NF; j++) v += (((double)f[j] - mu[j]) * isd[j]) * W1[(long)h * NF + j];
            a[h] = v > 0.0 ? v : 0.0;
        }
        int best = 0;
        for (int c = 0; c < C; c++) {
            double v = b2[c];
            const float *wr = W2 + (long)c * H;
            for (int h = 0; h < H; h++) v += a[h] * wr[h];
            s[c] = v;
            if (c > 0 && s[c] > s[best]) best = c;
        }
        unsigned char out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```