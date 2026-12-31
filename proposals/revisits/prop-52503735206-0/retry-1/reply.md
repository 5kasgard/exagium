```hypothesis
Family: label-rbf — an RBF-network classifier: M k-means prototypes over the raw 64-byte pixel vectors with per-prototype adaptive widths (gamma from each center's mean squared assigned distance, scaled by a tuned factor), softmax-free ridge readout solved in closed form on one-hot targets. Hypothesis: digit classes are roughly unimodal clusters in pixel space, so a few well-placed prototypes with Gaussian activations capture the nonlinear class boundaries a per-byte linear table cannot, approaching gbdt accuracy at far lower cost: inference is M distance sums + one exp per center + an M×C dot (~7-15k ops for M in {50,100,200}), versus 42k Ir/item for gbdt. Width scale and M are chosen on the tuning split (last 20% of train.in), then the model is retrained on all of train with fixed seeds, so reproduce gives byte-identical weights. Failure mode: if per-center k-means widths mis-fit (clusters of very different scale), val accuracy will stall near label-linear (≤0.96) at M=200; that would show the RBF basis is not competitive and the family should be dropped.
```
```python
"""label-rbf: k-means RBF network with per-center adaptive widths and closed-form ridge readout.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single process)
Hyperparameters M (prototypes) and width scale are chosen on the tuning split (last 20% of train.in in file
order), then k-means + ridge are rerun on all of train. Weights: int32 magic 0x31464252 ("RBF1"), d, C, M;
float32 centers[M][d], gamma[M], W2[M][C], b[C]. Score = sum_m exp(-gamma[m]*||x-c_m||^2) W2[m,:] + b."""
import json, struct, sys

import numpy as np

SEED, ITERS, LAM = 1, 15, 1e-2
MS, SCALES = [50, 100, 200], [0.5, 1.0, 2.0]
MAGIC = 0x31464252


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, M, rng):
    n = X.shape[0]
    C = X[rng.choice(n, M, replace=False)].astype(np.float64)
    x2 = (X * X).sum(1)[:, None]
    for _ in range(ITERS):
        c2 = (C * C).sum(1)[None, :]
        d = x2 - 2.0 * (X @ C.T) + c2
        a = d.argmin(1)
        new = C.copy()
        cnt = np.bincount(a, minlength=M)
        for m in range(M):
            if cnt[m]:
                new[m] = X[a == m].mean(0)
        C = new
    c2 = (C * C).sum(1)[None, :]
    d = x2 - 2.0 * (X @ C.T) + c2
    a = d.argmin(1)
    msd = np.zeros(M)
    cnt = np.bincount(a, minlength=M)
    for m in range(M):
        if cnt[m]:
            msd[m] = d[a == m, m].mean()
    msd[msd <= 0] = msd[msd > 0].mean() if (msd > 0).any() else 1.0
    return C, msd


def fit(X, y, C, M, scale, seed):
    rng = np.random.default_rng(seed)
    cents, msd = kmeans(X, M, rng)
    gamma = 1.0 / (2.0 * scale * msd)
    d2 = ((X * X).sum(1)[:, None] - 2.0 * (X @ cents.T) + (cents * cents).sum(1)[None, :]).clip(0)
    H = np.exp(-gamma[None, :] * d2)
    Y = np.zeros((len(y), C)); Y[np.arange(len(y)), y] = 1.0
    A = H.T @ H + LAM * np.eye(M)
    W2 = np.linalg.solve(A, H.T @ Y)
    b = Y.mean(0) - H.mean(0) @ W2
    return cents, gamma, W2, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    s = n - n // 5  # last 20% is the tuning split
    Xa, ya, Xv, yv = X[:s], y[:s], X[s:], y[s:]
    best = (-1.0, None)
    for M in MS:
        cents, gamma, W2, b = fit(Xa, ya, C, M, 1.0, SEED)
        d2 = ((Xv * Xv).sum(1)[:, None] - 2.0 * (Xv @ cents.T) + (cents * cents).sum(1)[None, :]).clip(0)
        for sc in SCALES:
            g = gamma / sc
            pred = np.argmax(np.exp(-g[None, :] * d2) @ W2 + b, 1)
            acc = float((pred == yv).mean())
            if acc > best[0]:
                best = (acc, (M, sc))
    M, sc = best[1]
    cents, gamma, W2, b = fit(X, y, C, M, sc, SEED)
    out = struct.pack("<4i", MAGIC, X.shape[1], C, M)
    out += cents.astype("<f4").tobytes() + gamma.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbf: k-means RBF network, ./infer weights.bin in.rec N
 * Score(x) = sum_m exp(-gamma[m]*||x-c_m||^2) * W2[m][:] + b[:]; argmax, first max wins.
 * Weights: int32 magic 0x31464252, d, C, M; float32 centers[M][d], gamma[M], W2[M][C], b[C]. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, d, C, M;
    memcpy(&mg, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&M, wb + 12, 4);
    if (mg != 0x31464252 || d < 1 || C < 1 || C > 256 || M < 1 ||
        nw != 16 + 4L * ((long)M * d + M + (long)M * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *cents = (const float *)(wb + 16), *gamma = cents + (long)M * d;
    const float *W2 = gamma + M, *b = W2 + (long)M * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * (size_t)C);
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int m = 0; m < M; m++) {
            const float *c = cents + (long)m * d;
            float dd = 0.0f;
            for (int j = 0; j < d; j++) { float e = (float)xi[j] - c[j]; dd += e * e; }
            float h = expf(-gamma[m] * dd);
            const float *w = W2 + (long)m * C;
            for (int c2 = 0; c2 < C; c2++) s[c2] += h * w[c2];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```