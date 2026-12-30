```hypothesis
Family: label-rbfkm — an RBF network whose Gaussian centers are k-means prototypes of the raw pixel-count vectors, with per-center widths set from nearest-center spacing, plus a direct linear skip from the 64 pixels to the classes. Everything is trained deterministically (seeded k-means++, full-batch softmax on the fixed features), so weights are byte-reproducible, and inference is a table lookup + two dot products. optdigits lives in a low-dim (64-D, values 0..16) space where class manifolds are well covered by a few hundred cluster centers, so ~P=64..128 RBF units + linear skip should reach GBDT-level accuracy (~0.98) at far lower per-item cost (~9k instructions vs 41743). If tuning-split accuracy stays below label-gbdt's 0.9791 and the frontier point (0.9854 @ 6333), the "prototypes cover digit manifolds" idea is wrong for this data.
```

```python
"""label-rbfkm: RBF network for label tasks with fixed-size byte items.
k-means Gaussian prototypes (seeded k-means++, deterministic Lloyd iterations), per-center
widths from nearest-center spacing, plus a linear skip layer; softmax head trained full-batch.
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, single thread, stdlib+numpy)
Weights: int32 magic 0x52424631, d, P, C; float32 sig[P], centers[P][d] (raw 0..16 units),
W[(P+d)][C], b[C].  Hyper-parameter P is chosen on the card's tuning split (last 20% of train.in,
file order), then the final model is trained on all of train."""
import json, math, struct, sys

import numpy as np

SEED = 1
GRID_P = [32, 64, 96, 128]
KM_ITERS = 50
EPOCHS = 600
LR, L2 = 2.0, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, P, rng):
    n = X.shape[0]
    # k-means++ init
    centers = [X[rng.integers(n)].copy()]
    d2 = ((X - centers[0]) ** 2).sum(1)
    for _ in range(P - 1):
        tot = d2.sum()
        if tot <= 0:
            centers.append(X[rng.integers(n)].copy())
        else:
            centers.append(X[rng.searchsorted(np.cumsum(d2), rng.random() * tot)].copy())
        d2 = np.minimum(d2, ((X - centers[-1]) ** 2).sum(1))
    Cm = np.array(centers)
    x2 = (X ** 2).sum(1)[:, None]
    for _ in range(KM_ITERS):
        d = x2 + (Cm ** 2).sum(1)[None, :] - 2.0 * (X @ Cm.T)
        lab = d.argmin(1)
        for p in range(P):
            m = lab == p
            if m.any():
                Cm[p] = X[m].mean(0)
            else:
                Cm[p] = X[rng.integers(n)]
    return Cm


def widths(Cm):
    dd = ((Cm[:, None, :] - Cm[None, :, :]) ** 2).sum(2)
    np.fill_diagonal(dd, np.inf)
    near = np.sqrt(dd.min(1))
    sig = np.maximum(0.5 * near, 1e-3)
    return sig


def feats(Xr, Cm, sig):
    d2 = ((Xr[:, None, :] - Cm[None, :, :]) ** 2).sum(2)
    H = np.exp(-d2 / (2.0 * sig ** 2)[None, :])
    return np.concatenate([H, Xr], axis=1)


def softmax_train(Z, y, C):
    n, F = Z.shape
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((F, C))
    b = np.zeros(C)
    for _ in range(EPOCHS):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        Pm = np.exp(S)
        Pm /= Pm.sum(1, keepdims=True)
        G = (Pm - Y) / n
        W -= LR * (Z.T @ G + L2 * W)
        b -= LR * G.sum(0)
    return W, b


def fit_predict(Xtr, ytr, Xte, P):
    rng = np.random.default_rng(SEED)
    Xs = Xtr.astype(np.float64) / 16.0
    Cm = kmeans(Xs, P, rng)
    sig = widths(Cm) * 16.0          # back to raw 0..16 units
    Cm = Cm * 16.0
    Ztr = feats(Xtr.astype(np.float64), Cm, sig)
    W, b = softmax_train(Ztr, ytr, 10)
    Zte = feats(Xte.astype(np.float64), Cm, sig)
    return (Zte @ W + b).argmax(1), Cm, sig, W, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    cut = n - n // 5  # tuning split: last 20% in file order
    best_P, best_acc = GRID_P[0], -1.0
    for P in GRID_P:
        pred, *_ = fit_predict(X[:cut], y[:cut], X[cut:], P)
        acc = (pred == y[cut:]).mean()
        if acc > best_acc:
            best_acc, best_P = acc, P
    pred, Cm, sig, W, b = fit_predict(X, y, X, best_P)
    P = Cm.shape[0]
    F = P + d
    out = struct.pack("<4i", 0x52424631, d, P, card["classes"])
    out += sig.astype("<f4").tobytes()
    out += Cm.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbfkm inference: ./infer weights.bin in.rec N
 * Weights (see train.py): int32 magic 0x52424631, d, P, C; float32 sig[P],
 * centers[P][d] (raw 0..16 units), W[(P+d)][C], b[C].
 * Per item: h_p = exp(-||x-c_p||^2 / (2 sig_p^2)); s = b + [h, x] @ W; argmax (first max wins). */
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
    int32_t magic, d, P, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&P, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x52424631 || d < 1 || d > 65536 || P < 1 || C < 1 || C > 256 ||
        nw != 16L + 4L * (P + (long)d * P + ((long)P + d) * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *sig = (const float *)(wb + 16);
    const float *cen = sig + P;
    const float *W = cen + (long)d * P;
    const float *b = W + ((long)P + d) * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * P), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int p = 0; p < P; p++) {
            const float *c = cen + (long)p * d;
            float dd = 0.0f;
            for (int j = 0; j < d; j++) { float e = (float)xi[j] - c[j]; dd += e * e; }
            float z = dd / (2.0f * sig[p] * sig[p]);
            h[p] = z < 60.0f ? expf(-z) : 0.0f;
        }
        for (int cc = 0; cc < C; cc++) s[cc] = b[cc];
        const float *Wr = W;
        for (int p = 0; p < P; p++) {
            float hp = h[p];
            if (hp != 0.0f)
                for (int cc = 0; cc < C; cc++) s[cc] += hp * Wr[cc];
            Wr += C;
        }
        for (int j = 0; j < d; j++) {
            float xj = (float)xi[j];
            if (xj != 0.0f)
                for (int cc = 0; cc < C; cc++) s[cc] += xj * Wr[cc];
            Wr += C;
        }
        unsigned char best = 0;
        for (int cc = 1; cc < C; cc++) if (s[cc] > s[best]) best = (unsigned char)cc;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```