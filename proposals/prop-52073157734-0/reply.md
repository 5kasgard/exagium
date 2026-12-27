```hypothesis
Family: label-nystrom — RBF-kernel ridge regression with Nyström landmarks, where the landmark squared-distance is computed as an additive per-byte lookup table (values 0..16 are discrete, so T[j][v][m] = (v/16 - c_jm)^2 can be precomputed exactly for all 64*256*landmark entries).
Why: an RBF-kernel ridge/SVM is known to reach ~0.99 on optdigits, well above label-gbdt's 0.9791, and the table trick makes the expensive distance computation just 64 adds per landmark (plus M cheap expf calls), so inference stays near GBDT cost instead of krr's 1.6M Ir/item.
Training is a closed-form solve (no epochs, no RNG): landmarks are picked by fixed stride, gamma and lambda chosen on the card's tuning split from a small deterministic grid, then refit on all of train — so byte-identical reruns are trivial.
What would show it fails: dev accuracy at or below 0.9791 (kernel too weak / landmarks too few), or Ir/item far above ~42k, meaning the additive-table distance trick didn't pay off.
```

```python
"""label-nystrom: RBF-kernel ridge regression with Nyström landmarks for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: stride landmarks, closed-form solve)
Squared distances to landmarks are additive over bytes (values 0..16), so inference uses a per-byte table
T[d][256][M] with T[j][v][m] = (v/16 - c_jm)^2, then K[m] = exp(-gamma * dist), scores = K^T alpha.
Weights: int32 magic 0x4E595331, d, M, C, float32 gamma; float32 landmarks[M*d], table T[d][256][M], alpha[M*C].
gamma in GAMMAS and lambda in LAMBDAS are picked on the tuning split (last 20% of train.in, file order),
using landmarks and a model fit on the first 80% only; then the final model is refit on all of train."""
import json
import struct
import sys

import numpy as np

M = 256
GAMMAS = [0.25, 0.5, 1.0, 2.0, 4.0]
LAMBDAS = [1e-3, 1e-2, 1e-1]
MAGIC = 0x4E595331


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dists(Z, Cm):
    """Squared euclidean distances rows of Z to rows of Cm, float32."""
    out = np.empty((len(Z), len(Cm)), np.float64)
    for s in range(0, len(Z), 512):
        diff = Z[s:s + 512, None, :] - Cm[None, :, :]
        out[s:s + 512] = (diff * diff).sum(-1)
    return out


def fit(Ztr, ytr, Cm, gamma, lam, C):
    K = np.exp(-gamma * dists(Ztr, Cm))
    Y = np.zeros((len(ytr), C))
    Y[np.arange(len(ytr)), ytr] = 1.0
    alpha = np.linalg.solve(K + lam * np.eye(len(ytr)), Y)
    return alpha


def predict(Z, Cm, gamma, alpha):
    return (np.exp(-gamma * dists(Z, Cm)) @ alpha).argmax(axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    Z = X.astype(np.float64) / 16.0
    ntr = n - n // 5  # tuning split = last 20%, model selection fits on the first 80%

    idx = np.linspace(0, ntr - 1, M).astype(np.int64)
    Cm = Z[idx]

    Dtr = dists(Z[:ntr], Cm)
    Dtu = dists(Z[ntr:], Cm)
    best = (-1.0, GAMMAS[0], LAMBDAS[0])
    for g in GAMMAS:
        Ktr = np.exp(-g * Dtr)
        Ktu = np.exp(-g * Dtu)
        Ytr = np.zeros((ntr, C))
        Ytr[np.arange(ntr), y[:ntr]] = 1.0
        for lam in LAMBDAS:
            alpha = np.linalg.solve(Ktr + lam * np.eye(ntr), Ytr)
            acc = float((Ktu @ alpha).argmax(axis=1 == 0) .any() if False else
                        ((Ktu @ alpha).argmax(axis=1) == y[ntr:]).mean())
            if acc > best[0]:
                best = (acc, g, lam)
    g, lam = best[1], best[2]

    # final model: landmarks and fit over all of train
    fidx = np.linspace(0, n - 1, M).astype(np.int64)
    Fm = Z[fidx]
    alpha = fit(Z, y, Fm, g, lam, C)

    vals = np.arange(256, dtype=np.float64) / 16.0
    diff = vals[:, None] - Fm.T[None, :, :]          # (256, d, M)
    T = np.transpose(diff * diff, (1, 0, 2)).astype(np.float32)  # (d, 256, M)
    out = (struct.pack("<4if", MAGIC, d, M, C, g)
           + Fm.astype("<f4").tobytes()
           + T.astype("<f4").tobytes()
           + alpha.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-nystrom infer: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x4E595331, d, M, C; float32 gamma; float32 landmarks[M*d] (unused at inference),
 * float32 T[d][256][M] with T[j][v][m] = (v/16 - c_jm)^2, float32 alpha[M][C].
 * Per item: dist[m] = sum_j T[j][x_j][m]; K[m] = exp(-gamma*dist[m]); score[c] = sum_m K[m]*alpha[m][c]. */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 20 || w[0] != 0x31 || w[1] != 0x53 || w[2] != 0x59 || w[3] != 0x4E) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, M, C;
    float gamma;
    memcpy(&d, w + 4, 4); memcpy(&M, w + 8, 4); memcpy(&C, w + 12, 4); memcpy(&gamma, w + 16, 4);
    if (d < 1 || d > 65536 || M < 1 || M > 65536 || C < 1 || C > 256 || !(gamma > 0.0f) ||
        nw != 20 + 4L * ((long)M * d + (long)d * 256 * M + (long)M * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(w + 20);            /* d*256*M */
    const float *A = T + (long)d * 256 * M;              /* M*C */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dist = malloc(sizeof(float) * M), *K = malloc(sizeof(float) * M), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int m = 0; m < M; m++) dist[m] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * M;
            for (int m = 0; m < M; m++) dist[m] += t[m];
        }
        for (int m = 0; m < M; m++) K[m] = expf(-gamma * dist[m]);
        for (int c = 0; c < C; c++) s[c] = 0.0f;
        for (int m = 0; m < M; m++) {
            float km = K[m];
            const float *a = A + (long)m * C;
            for (int c = 0; c < C; c++) s[c] += km * a[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```