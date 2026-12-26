```hypothesis
Family: label-anomfeat — hand-crafted time-series anomaly features (global/segment means+stds, rolling-mean deviation spike scores, max/mean absolute first differences, half-window level shift, and normalized 6-bin DFT magnitudes of the first and second 32 samples) fed to a small standardized ReLU MLP (16 hidden units), trained with Adam exactly like label-linear.
Why it should do well: the three anomaly types (±8 sd spike, +6 sd level shift, frequency change) are nearly linearly separable in this feature space, whereas label-linear must learn them from raw byte lookups with no notion of time order. The feature MLP should gain several accuracy points on dev; inference cost stays tiny (a few hundred flops per item, similar to or below label-linear's 64×256 table lookups).
Falsification: if dev accuracy does not exceed label-linear (or the majority floor of ~0.895), or per-item cost is higher, the family fails.
Determinism: fixed seed, single-threaded numpy, float64 features exported so C matches training exactly.
```

```python
"""label-anomfeat: hand-crafted anomaly features + small ReLU MLP for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (float64, computed identically in infer.c): global mean, std; per-16-sample segment mean/std (4 each);
top-2 |y - mean of 6 clipped neighbours| (spike); max and mean |first difference|; |mean(last32)-mean(first32)|
(level shift); normalized DFT magnitudes k=1..6 of first and second 32 samples (12).
Weights: int32 magic 0x41464D31, nf, H, C; float64 mu[nf], invsd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x41464D31
SEED, H, LR, L2, BATCH, EPOCHS = 1, 16, 3e-3, 1e-4, 64, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Y):
    n = Y.shape[0]
    out = [Y.mean(1), Y.std(1)]
    seg = Y.reshape(n, 4, 16)
    out.extend([seg.mean(2)[:, s] for s in range(4)])
    out.extend([seg.std(2)[:, s] for s in range(4)])
    idx = np.arange(Y.shape[1])
    loc = np.zeros_like(Y)
    for off in (-3, -2, -1, 1, 2, 3):
        loc += Y[:, np.clip(idx + off, 0, Y.shape[1] - 1)]
    loc /= 6.0
    srt = np.sort(np.abs(Y - loc), axis=1)
    out.append(srt[:, -1]); out.append(srt[:, -2])
    d = np.abs(np.diff(Y, axis=1))
    out.append(d.max(1)); out.append(d.mean(1))
    out.append(np.abs(Y[:, 32:].mean(1) - Y[:, :32].mean(1)))
    ang = 2 * np.pi * np.outer(np.arange(1, 7), np.arange(32)) / 32.0
    cs, sn = np.cos(ang), np.sin(ang)
    for h in (0, 1):
        s32 = Y[:, h * 32:(h + 1) * 32]
        re, im = s32 @ cs.T, s32 @ sn.T
        m = np.sqrt(re * re + im * im)
        m = m / (m.sum(1, keepdims=True) + 1e-9)
        out.extend([m[:, k] for k in range(6)])
    return np.stack(out, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Y = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    F = features(Y)
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    inv = np.where(sd > 1e-12, 1.0 / np.where(sd > 1e-12, sd, 1.0), 1.0)
    Z = ((F - mu) * inv).astype(np.float64)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (nf, H)) * math.sqrt(6.0 / nf))
    b1 = np.zeros(H); W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)); b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = len(y)
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            hnp = np.maximum(S, 0.0)
            G = hnp @ W2 + b2
            G = G - G.max(1, keepdims=True)
            P = np.exp(G); P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P /= len(yy)
            gh = (P @ W2.T) * (S > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hnp.T @ P + L2 * W2, P.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, nf, H, C)
    for arr in [mu, inv, W1.reshape(-1), b1, W2.reshape(-1), b2]:
        out += np.ascontiguousarray(arr).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Recomputes the same float64 features as train.py, then a small ReLU MLP; writes one class byte per record. */
#include <math.h>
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

#define NF 27
#define SEG 16

static void features(const unsigned char *xb, int n, double *f) {
    double y[512];
    int i, k, h;
    for (i = 0; i < n; i++) y[i] = xb[i] * 8.0 / 255.0 - 4.0;
    double mean = 0.0;
    for (i = 0; i < n; i++) mean += y[i];
    mean /= n;
    double var = 0.0;
    for (i = 0; i < n; i++) var += (y[i] - mean) * (y[i] - mean);
    var /= n;
    f[0] = mean; f[1] = sqrt(var);
    int base = 2;
    for (int s = 0; s < 4; s++) {
        double m = 0.0, v = 0.0;
        for (i = s * SEG; i < (s + 1) * SEG; i++) m += y[i];
        m /= SEG;
        for (i = s * SEG; i < (s + 1) * SEG; i++) v += (y[i] - m) * (y[i] - m);
        f[base + s] = m;
        f[base + 4 + s] = sqrt(v / SEG);
    }
    base += 8;
    double a[512];
    for (i = 0; i < n; i++) {
        double loc = 0.0;
        for (int off = -3; off <= 3; off++) {
            if (!off) continue;
            int j = i + off; if (j < 0) j = 0; if (j > n - 1) j = n - 1;
            loc += y[j];
        }
        loc /= 6.0;
        a[i] = fabs(y[i] - loc);
    }
    double m1 = 0.0, m2 = 0.0;
    for (i = 0; i < n; i++) {
        if (a[i] > m1) { m2 = m1; m1 = a[i]; }
        else if (a[i] > m2) m2 = a[i];
    }
    f[base] = m1; f[base + 1] = m2; base += 2;
    double dmax = 0.0, dsum = 0.0;
    for (i = 0; i + 1 < n; i++) {
        double e = fabs(y[i + 1] - y[i]);
        if (e > dmax) dmax = e;
        dsum += e;
    }
    f[base] = dmax; f[base + 1] = dsum / (n > 1 ? n - 1 : 1); base += 2;
    double m0 = 0.0, m1h = 0.0;
    for (i = 0; i < n / 2; i++) { m0 += y[i]; m1h += y[n / 2 + i]; }
    m0 /= n / 2; m1h /= n / 2;
    f[base] = fabs(m1h - m0); base += 1;
    for (h = 0; h < 2; h++) {
        double mag[6], sum = 0.0;
        for (k = 1; k <= 6; k++) {
            double re = 0.0, im = 0.0;
            for (i = 0; i < 32; i++) {
                double ang = 2.0 * M_PI * k * i / 32.0;
                re += y[h * 32 + i] * cos(ang);
                im += y[h * 32 + i] * sin(ang);
            }
            mag[k - 1] = sqrt(re * re + im * im);
            sum += mag[k - 1];
        }
        for (k = 0; k < 6; k++) f[base + k] = mag[k] / (sum + 1e-9);
        base += 6;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf, H, C;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x41464D31 || nf != NF || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 8L * (2L * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16), *invs = mu + nf;
    const double *W1 = invs + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *z = malloc(sizeof(double) * nf), *hh = malloc(sizeof(double) * H), *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != nf - nf + 64 || (int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, 64, z);
        for (int j = 0; j < nf; j++) z[j] = (z[j] - mu[j]) * invs[j];
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < nf; j++) a += z[j] * W1[(long)j * H + u];
            hh[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double a = b2[c];
            for (int u = 0; u < H; u++) a += hh[u] * W2[(long)u * C + c];
            s[c] = a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```