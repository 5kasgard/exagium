```hypothesis
Family: label-rbfnet — an RBF-network classifier distilled into the same per-byte lookup-table format as label-linear.
Why here: optdigits pixels are counts on a small 8x8 grid, so a squared-distance table T[64][256][M] (pixel value vs
k-means center coordinate) lets infer.c compute exact squared distances to M centers by summing 64 table rows — a
handful of adds per item. A radial-basis hidden layer with class-wise ridge heads fits digit manifolds better than a
pure linear table (label-linear 0.9613) while costing far less than gbdt's 41743 Ir/item (~4-6k Ir/item expected).
Centers come from seeded k-means; (gamma, lambda) chosen on the card's tuning split only, then retrained on all of train.
Failure mode: if dev accuracy stays below ~0.979 (gbdt) or above-cost, k-means centers on z-scored pixels are too coarse
and the family should be dropped; if exp() saturates badly (many centers get zero weight) widen the gamma grid.
```

```python
"""label-rbfnet: RBF-network classifier for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single process, single thread)
Pipeline: z-score per byte position (ordinal) -> k-means centers (seeded Lloyd, fixed iters) -> RBF features
f_m = exp(-gamma * ||z - c_m||^2) -> ridge least squares to one-hot targets with bias.
Hyperparameters (gamma, lambda) are picked on the tuning split (last 20% of train.in in file order), then
k-means + ridge are re-run on all of train with the chosen settings.
Weights format (all little-endian): int32 magic 0x52424631, d, M, C; float32 gamma;
float32 T[d][256][M] with T[j][v][m] = (z_j(v) - c_jm)^2; float32 W2[M][C]; float32 b2[C]."""
import json, struct, sys

import numpy as np

M = 96
SEED = 1
KM_ITERS = 25
GAMMAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
LAMBDAS = [0.01, 0.1, 1.0, 10.0]
MAGIC = 0x52424631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(Z, M, rng):
    n = len(Z)
    Cc = Z[rng.choice(n, M, replace=False)].astype(np.float64)
    for _ in range(KM_ITERS):
        d2 = (Z * Z).sum(1)[:, None] - 2.0 * Z @ Cc.T + (Cc * Cc).sum(1)[None, :]
        lab = np.argmin(d2, axis=1)
        for m in range(M):
            mask = lab == m
            if mask.any():
                Cc[m] = Z[mask].mean(0)
            else:
                far = np.argmax(d2[np.arange(n), lab])
                Cc[m] = Z[far]
    return Cc


def feats(Z, Cc, gamma):
    d2 = (Z * Z).sum(1)[:, None] - 2.0 * Z @ Cc.T + (Cc * Cc).sum(1)[None, :]
    e = -gamma * d2
    np.clip(e, -700.0, 0.0, out=e)
    return np.exp(e)


def fit(F, y, C, lam):
    Fb = np.concatenate([F, np.ones((len(F), 1))], axis=1)
    A = Fb.T @ Fb + lam * np.eye(Fb.shape[1])
    Ws = np.linalg.solve(A, Fb.T @ np.eye(C, dtype=np.float64)[y])
    return Ws[:-1], Ws[-1]


def predict(F, W2, b2):
    return np.argmax(F @ W2 + b2, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    mu = X.mean(0).astype(np.float64)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    Y1 = np.eye(C, dtype=np.float64)[y]

    ntr = n - n // 5  # tuning split: last 20% in file order
    rng = np.random.default_rng(SEED)

    # choose (gamma, lambda) on the tuning split only
    Cc_tr = kmeans(Z[:ntr], M, np.random.default_rng(SEED))
    best, best_g, best_l = -1.0, GAMMAS[0], LAMBDAS[0]
    for g in GAMMAS:
        F = feats(Z[:ntr], Cc_tr, g)
        for lam in LAMBDAS:
            W2, b2 = fit(F, y[:ntr], C, lam)
            acc = (predict(F, W2, b2) == y[:ntr]).mean()
            if acc > best:
                best, best_g, best_l = acc, g, lam

    # final model on all of train with chosen settings
    Cc = kmeans(Z, M, np.random.default_rng(SEED))
    F = feats(Z, Cc, best_g)
    W2, b2 = fit(F, y, C, best_l)
    print("tuning acc %.4f gamma %g lambda %g" % (best, best_g, best_l), file=sys.stderr)

    # export squared-distance tables: T[j][v][m] = (z_j(v) - c_jm)^2
    vs = (np.arange(256, dtype=np.float64)[:, None] - mu[None, :]) / sd[None, :]  # 256 x d
    T = np.empty((d, 256, M), dtype=np.float64)
    for j in range(d):
        T[j] = (vs[:, j][:, None] - Cc[None, :, j]) ** 2
    out = struct.pack("<4i", MAGIC, d, M, C) + struct.pack("<f", best_g)
    out += T.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbfnet inference: ./infer weights.bin in.rec N
 * Weights format (see train.py): int32 magic 0x52424631, d, M, C; float32 gamma;
 * float32 T[d][256][M] (squared distances per byte value), float32 W2[M][C], float32 b2[C].
 * Per item: acc[m] = sum_j T[j][x_j][m] = ||z - c_m||^2; h_m = exp(-gamma*(acc[m]-min_m acc[m]));
 * score_c = b2[c] + sum_m h_m * W2[m][c]; output argmax class (first max wins). */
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
    if (nw < 20 || memcmp(wb, "RBF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, M, C;
    float gamma;
    memcpy(&d, wb + 4, 4); memcpy(&M, wb + 8, 4); memcpy(&C, wb + 12, 4); memcpy(&gamma, wb + 16, 4);
    if (d < 1 || d > 65536 || M < 1 || M > 65536 || C < 1 || C > 256 || !(gamma >= 0.0f)) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    double need = 20.0 + 4.0 * ((double)d * 256 * M + (double)M * C + C);
    if ((double)nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(wb + 20);
    const float *W2 = T + (long)d * 256 * M;
    const float *b2 = W2 + (long)M * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * M);
    float *h = malloc(sizeof(float) * M);
    float *s = malloc(sizeof(float) * C);
    if (!acc || !h || !s) { fprintf(stderr, "oom\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int m = 0; m < M; m++) acc[m] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * M;
            for (int m = 0; m < M; m++) acc[m] += t[m];
        }
        float dmin = acc[0];
        for (int m = 1; m < M; m++) if (acc[m] < dmin) dmin = acc[m];
        for (int m = 0; m < M; m++) {
            float e = -gamma * (acc[m] - dmin);
            h[m] = e < -700.0f ? 0.0f : expf(e);
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int m = 0; m < M; m++) {
            float hm = h[m];
            if (hm > 0.0f) {
                const float *w = W2 + (long)m * C;
                for (int c = 0; c < C; c++) s[c] += hm * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```