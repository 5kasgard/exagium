```hypothesis
Family: label-rff — Random Fourier Features approximating an RBF kernel, plus multinomial logistic regression (Rahimi & Recht 2007). Digits of the same class form roughly Gaussian clusters in pixel space, so an RBF-kernel classifier should beat the linear model (0.9613) and reach GBDT-level accuracy; the Nyström-free RFF map keeps inference at one 64×D matvec plus D cosines (D=256 → ~17k mults/item), cheaper than label-gbdt's 42k Ir/item. Bandwidth gamma is chosen on the card's tuning split (last 20% of train.in), then the final model is trained on all of train. Failure signature: if tuned dev accuracy lands clearly below 0.979 without beating GBDT on cost, the RBF-kernel assumption adds nothing here and the family should be dropped. Success: ≥0.9791 dev accuracy at lower Ir/item than label-gbdt, or ≥0.977 at well under 10k Ir/item.
```

```python
"""label-rff: Random Fourier Features (RBF kernel approximation) + multinomial logistic.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Gamma is picked on the tuning split (last 20% of train.in, file order), then refit on all of train.
Weights: int32 magic 0x31524646 ('RFF1'), d, D, C; float32 w[d*D], b[D], W[D*C], b2[C].
Feature j of a raw byte vector x: f[j] = sqrt(2/D) * cos(w_j . x + b[j]); scores = f @ W + b2."""
import json, math, struct, sys

import numpy as np

SEED, D, L2, LR, EPOCHS = 1, 256, 1e-4, 0.05, 300
GAMMAS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X, w, b):
    return math.sqrt(2.0 / D) * np.cos(X @ w + b)


def fit_logistic(Z, y, C):
    n, dz = Z.shape
    W = np.zeros((dz, C), np.float64)
    b2 = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b2); vb = np.zeros_like(b2)
    Y = np.eye(C)[y]
    t = 0
    for _ in range(EPOCHS):
        S = Z @ W + b2
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        t += 1
        for p, g, m, v in ((W, gW, mW, vW), (b2, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b2


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)

    ntr = (n * 4) // 5  # tuning split: last 20%, file order
    best_g, best_acc = GAMMAS[0], -1.0
    for g in GAMMAS:
        r = np.random.default_rng(SEED + 0x9E3779B9)
        w = r.normal(0.0, 1.0, (d, D)) * math.sqrt(g)
        b = r.uniform(0.0, 2.0 * math.pi, D)
        W, b2 = fit_logistic(features(X[:ntr], w, b), y[:ntr], C)
        S = features(X[ntr:], w, b) @ W + b2
        acc = float((S.argmax(axis=1) == y[ntr:]).mean())
        if acc > best_acc:
            best_g, best_acc = g, acc

    r = np.random.default_rng(SEED + 0x9E3779B9)
    w = r.normal(0.0, 1.0, (d, D)) * math.sqrt(best_g)
    b = r.uniform(0.0, 2.0 * math.pi, D)
    W, b2 = fit_logistic(features(X, w, b), y, C)

    out = struct.pack("<4i", 0x31524646, d, D, C)
    out += w.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x31524646, d, D, C; float32 w[d*D], b[D], W[D*C], b2[C].
 * For each d-byte record: f[j] = sqrt(2/D)*cos(w_j.x + b[j]); argmax of f@W + b2 (first max wins). */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31524646) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d < 1 || D < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)d * D + D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *w = (const float *)(hd + 4), *b = w + (long)d * D;
    const float *W = b + D, *b2 = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *f = malloc(sizeof(float) * D), *s = malloc(sizeof(float) * C);
    double scale = sqrt(2.0 / (double)D);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < D; j++) {
            double a = (double)b[j];
            const float *wj = w + (long)j * d;
            for (int t = 0; t < d; t++) a += (double)wj[t] * (double)xi[t];
            f[j] = (float)(scale * cos(a));
        }
        unsigned char best = 0;
        for (int c = 0; c < C; c++) {
            double sc = (double)b2[c];
            for (int j = 0; j < D; j++) sc += (double)f[j] * (double)W[(long)j * C + c];
            s[c] = (float)sc;
            if (c > 0 && s[c] > s[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```