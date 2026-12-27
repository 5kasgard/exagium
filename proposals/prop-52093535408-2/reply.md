```hypothesis
Family: label-fex (anomaly feature extractor + linear head). The three injected anomaly types
are each isolated by a cheap, physical feature of the 64-byte window: a single-sample spike
shows up as a large deviation from the average of its neighbours; a level shift as a large
first-half/second-half mean difference; a frequency change as redistributed DFT energy across
bins 1..6 and raised roughness. A 12-feature logistic regression trained on these should
separate the classes far better than a 64-input table-linear model, which must learn the
same structure from raw bytes. Features are computed identically in train (numpy float64)
and infer (C double); feature standardisation is folded into the exported weights.
Result showing failure: dev accuracy at or below label-linear's (i.e. no gain over ~90%
majority-adjusted linear baseline) would show the hand features do not capture the
injected perturbations and the family should be dropped.
```

```python
"""label-fex: hand-crafted anomaly features (DFT magnitudes, neighbour-deviation spike score,
half-mean shift, roughness) + logistic regression for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Weights: int32 magic 0x46455831, D, C; float32 W[D*C] row-major, b[C].
Feature standardisation (mean/sd from train) is folded into W and b so infer uses raw features."""
import json, struct, sys

import numpy as np

D, C_STEPS, LR, L2 = 12, 4000, 0.05, 1e-4
MAGIC = 0x46455831


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    x = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    mag = np.abs(np.fft.rfft(x, axis=1)[:, 1:7]) / 64.0
    spike = np.abs(x[:, 1:-1] - (x[:, :-2] + x[:, 2:]) * 0.5).max(axis=1)
    half = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    rough1 = np.abs(np.diff(x, axis=1)).mean(axis=1)
    rough2 = np.abs(x[:, 2:] - x[:, :-2]).mean(axis=1)
    ratio = mag[:, 2:].sum(axis=1) / (mag[:, :2].sum(axis=1) + 1e-6)
    mean = x.mean(axis=1)
    return np.column_stack([mag, spike, half, rough1, rough2, ratio, mean])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    n = F.shape[0]
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Z = np.column_stack([Z, np.ones(n)])  # augment with bias column
    K = D + 1
    W = np.zeros((K, C))
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    for t in range(1, C_STEPS + 1):
        S = Z @ W
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        grad = Z.T @ G + L2 * W
        grad[D] -= L2 * W[D]  # do not regularise bias
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad * grad
        W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # fold standardisation: raw feature f -> (f - mu)/sd @ W[:D] + W[D]
    Wr = W[:D] / sd[:, None]
    br = W[D] - (mu / sd) @ W[:D]
    out = struct.pack("<4i", MAGIC, D, C, 0) + Wr.astype("<f4").tobytes() + br.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fex: ./infer weights.bin in.rec N
 * Computes the same 12 anomaly features as train.py (double precision), then argmax of a
 * linear head. Weights: int32 magic 0x46455831, D, C, spare; float32 W[D*C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 12

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b || fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "FEX1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd0, dW, C, spare;
    memcpy(&hd0, wb, 4); memcpy(&dW, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&spare, wb + 12, 4);
    (void)hd0; (void)spare;
    if (dW != D || C < 1 || C > 256 || nw != 16 + 4L * ((long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(wb + 16), *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k < 3) { fprintf(stderr, "record %ld too short\n", i); return 3; }
        double f[D] = {0};
        double re[7] = {0}, im[7] = {0};
        for (int t = 0; t < (int)k && t < 64; t++) {
            double v = r[t] * (8.0 / 255.0) - 4.0;
            for (int c = 1; c <= 6; c++) {
                double a = 2.0 * M_PI * c * t / 64.0;
                re[c] += v * cos(a); im[c] -= v * sin(a);
            }
        }
        double spike = 0.0, rough1 = 0.0, rough2 = 0.0, halfa = 0.0, halfb = 0.0, mean = 0.0;
        double prev = 0.0, prev2 = 0.0;
        int n = (int)k < 64 ? (int)k : 64;
        for (int t = 0; t < n; t++) {
            double v = r[t] * (8.0 / 255.0) - 4.0;
            mean += v;
            if (t < 32) halfa += v; else halfb += v;
            if (t >= 1) rough1 += fabs(v - prev);
            if (t >= 2) rough2 += fabs(v - prev2);
            if (t >= 1 && t + 1 < n) {
                double nb = (prev + r[t + 1] * (8.0 / 255.0) - 4.0) * 0.5;
                double s = fabs(v - nb);
                if (s > spike) spike = s;
            }
            prev2 = prev; prev = v;
        }
        for (int c = 1; c <= 6; c++) f[c - 1] = sqrt(re[c] * re[c] + im[c] * im[c]) / 64.0;
        f[6] = spike;
        f[7] = halfa / 32.0 - halfb / (double)(n - 32 > 0 ? n - 32 : 1);
        f[8] = rough1 / (n - 1 > 0 ? n - 1 : 1);
        f[9] = rough2 / (n - 2 > 0 ? n - 2 : 1);
        double lo = f[0] + f[1] + 1e-6, hi = f[2] + f[3] + f[4] + f[5];
        f[10] = hi / lo;
        f[11] = mean / n;
        int best = 0; double bs = b[0];
        for (int c = 1; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < D; j++) s += f[j] * W[(long)j * C + c];
            if (s > bs) { bs = s; best = c; }
        }
        unsigned char ob = (unsigned char)best;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&ob, 1, 1, stdout);
    }
    free(wb); free(x);
    return 0;
}
```