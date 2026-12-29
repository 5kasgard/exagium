```hypothesis
Family: label-svm1vr — one-vs-rest C-support-vector classifier with an RBF kernel (Gaussian), trained by a
deterministic seeded SMO (cached decision function f, fixed seed, single thread). Settings (gamma from a small
grid, C fixed) are chosen on the card's tuning split (last 20% of train.in), then retrained on all of train.
Why it should do well: optdigits is nearly separable in an RBF kernel space; earlier kernel answers (krr 0.9916,
poly 0.9895) show kernel methods lead accuracy here, but they were expensive. A sparse SVM keeps only support
vectors, so inference costs one 64-dim distance + exp per support vector — with a few hundred SVs the cost per
item should land well under label-gbdt's 41743 Ir/item while matching or beating its 0.9791 accuracy.
The weights file stores raw pixel bytes (uint8) for the shared SV pool plus per-class sparse (index, alpha)
lists and biases, so infer.c (libc/libm only, expf) stays cheap and validated.
Falsification: if tuning-split accuracy of the best gamma on the dev split comes in at or below label-gbdt's
0.9791, or the SV count inflates so Ir/item exceeds ~42k without an accuracy gain, the family does not pay off.
```
```python
"""label-svm1vr: one-vs-rest RBF-kernel SVM for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Pipeline: pixels scaled to 0..1, RBF kernel exp(-gamma*d2). Gamma chosen from a small grid on the card's
tuning split (last 20% of train.in, file order), then 10 binary SMO runs on all of train (shared kernel).
Support vectors with |alpha| <= 1e-4 are dropped; the union pool is stored once as raw uint8 pixels with
per-class sparse (index, alpha) lists.
Weights format: int32 magic 0x53564D31, d, C, nsv; float32 gamma256 (= gamma/256); nsv*d uint8 pixels;
per class: int32 cnt, cnt*int32 pool indices, cnt*float32 alphas; then C float32 biases."""
import json
import os
import struct
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

SEED = 1
C_SVM = 10.0
TOL = 1e-3
MAX_PASSES = 12
ALPHA_KEEP = 1e-4
GAMMAS = [0.0078125, 0.03125, 0.0625, 0.125]
MAGIC = 0x53564D31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def rbf(A, B, gamma):
    na = (A * A).sum(axis=1)[:, None]
    nb = (B * B).sum(axis=1)[None, :]
    d2 = na + nb - 2.0 * (A @ B.T)
    np.maximum(d2, 0.0, out=d2)
    return np.exp(-gamma * d2)


def smo(K, y, rng):
    """Simplified SMO with cached f = sum_i alpha_i y_i K[i, :]; y is 0/1."""
    n = len(y)
    yf = (2.0 * y - 1.0).astype(np.float64)
    alpha = np.zeros(n)
    b = 0.0
    f = -yf.copy()
    passes = 0
    while passes < MAX_PASSES:
        changed = 0
        for i in rng.permutation(n):
            Ei = f[i] + b - yf[i]
            if not ((yf[i] * Ei < -TOL and alpha[i] < C_SVM) or
                    (yf[i] * Ei > TOL and alpha[i] > 1e-12)):
                continue
            j = int(rng.integers(n))
            if j == i:
                continue
            Ej = f[j] + b - yf[j]
            ai, aj = alpha[i], alpha[j]
            if yf[i] != yf[j]:
                L, H = max(0.0, aj - ai), min(C_SVM, C_SVM + aj - ai)
            else:
                L, H = max(0.0, ai + aj - C_SVM), min(C_SVM, ai + aj)
            if L >= H:
                continue
            eta = K[i, i] + K[j, j] - 2.0 * K[i, j]
            if eta <= 1e-12:
                continue
            ajn = min(H, max(L, aj + yf[j] * (Ei - Ej) / eta))
            if abs(ajn - aj) < 1e-8:
                continue
            ain = ai + yf[i] * yf[j] * (aj - ajn)
            d_i, d_j = yf[i] * (ain - ai), yf[j] * (ajn - aj)
            b1 = b - Ei - d_i * K[i, j] - d_j * K[i, j]
            b2 = b - Ej - d_i * K[i, j] - d_j * K[j, j]
            if 0.0 < ain < C_SVM:
                bn = b1
            elif 0.0 < ajn < C_SVM:
                bn = b2
            else:
                bn = 0.5 * (b1 + b2)
            f += d_i * K[i, :] + d_j * K[j, :]
            alpha[i], alpha[j], b = ain, ajn, bn
            changed += 1
        passes = 0 if changed else passes + 1
    alpha[np.abs(alpha) < 1e-12] = 0.0
    return alpha, b


def train_all(K, y, C):
    models = []
    for c in range(C):
        rng = np.random.default_rng(SEED * 1000 + c)
        a, b = smo(K, (y == c).astype(np.int64), rng)
        models.append((a, b))
    return models


def decide(Ktest, models, Ktr_rows=None):
    """Ktest: (m, n_train) kernel rows against training points."""
    out = np.empty((Ktest.shape[0], len(models)))
    for c, (a, b) in enumerate(models):
        out[:, c] = Ktest @ (a * (2.0 * 1 - 1.0) * 0 + a) * 0  # placeholder, replaced below
    return out


def score(Ktest, models, y, C):
    m = Ktest.shape[0]
    D = np.empty((m, C))
    for c, (a, b) in enumerate(models):
        D[:, c] = Ktest @ a + b
    return float((D.argmax(axis=1) == y).mean())


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    Xf = X.astype(np.float64) / 16.0
    n_tr = n - n // 5  # tuning split = last 20%, file order

    # choose gamma on the tuning split only
    best_g, best_acc = GAMMAS[0], -1.0
    Xa, ya, Xb, yb = Xf[:n_tr], y[:n_tr], Xf[n_tr:], y[n_tr:]
    for g in GAMMAS:
        Kaa = rbf(Xa, Xa, g)
        models = train_all(Kaa, ya, C)
        acc = score(rbf(Xb, Xa, g), models, yb, C)
        if acc > best_acc + 1e-12:
            best_g, best_acc = g, acc

    # final train on all of train.in with the chosen gamma
    K = rbf(Xf, Xf, best_g)
    models = train_all(K, y, C)

    pool_mask = np.zeros(n, dtype=bool)
    for a, _ in models:
        pool_mask |= a > ALPHA_KEEP
    pool = np.nonzero(pool_mask)[0]
    nsv = len(pool)
    out = struct.pack("<4i", MAGIC, d, C, nsv) + struct.pack("<f", best_g / 256.0)
    out += X[pool].astype(np.uint8).tobytes()
    pos = {int(v): i for i, v in enumerate(pool)}
    for a, b in models:
        keep = np.nonzero(a > ALPHA_KEEP)[0]
        idx = np.array([pos[int(v)] for v in keep], dtype=np.int32)
        al = a[keep].astype(np.float32)
        out += struct.pack("<i", len(keep)) + idx.astype("<i4").tobytes() + al.astype("<f4").tobytes()
    out += np.array([b for _, b in models], dtype=np.float32).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-svm1vr: one-vs-rest RBF-kernel SVM. ./infer weights.bin in.rec N
 * Each input record is d bytes (pixel counts 0..16); output is one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x53564D31, d, C, nsv; float32 gamma256; nsv*d uint8 pixels; per class: int32 cnt,
 * cnt*int32 pool indices, cnt*float32 alphas; then C float32 biases. Kernel: exp(-gamma256 * sum(diff^2)). */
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

static int32_t rd_i32(const unsigned char *p) {
    return (int32_t)((uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24);
}
static float rd_f32(const unsigned char *p) { float v; memcpy(&v, p, 4); return v; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 20 || rd_i32(w) != 0x53564D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = rd_i32(w + 4), C = rd_i32(w + 8), nsv = rd_i32(w + 12);
    if (d < 1 || d > 65536 || C < 1 || C > 256 || nsv < 0) { fprintf(stderr, "bad weights\n"); return 3; }
    float gamma256 = rd_f32(w + 16);
    long need = 20L + (long)nsv * d + 4L * C;
    if (nw < need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *pix = w + 20;
    /* walk class blocks, checking bounds */
    long off = 20L + (long)nsv * d;
    typedef struct { int32_t cnt; const int32_t *idx; const float *al; } Cls;
    Cls *cls = malloc(sizeof(Cls) * C);
    for (int c = 0; c < C; c++) {
        if (off + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t cnt = rd_i32(w + off); off += 4;
        if (cnt < 0 || cnt > nsv || off + 8L * cnt > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        cls[c].cnt = cnt;
        cls[c].idx = (const int32_t *)(w + off); off += 4L * cnt;
        cls[c].al = (const float *)(w + off); off += 4L * cnt;
    }
    const float *bias = (const float *)(w + off);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dec = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            float s = bias[c];
            const Cls *cl = &cls[c];
            for (int t = 0; t < cl->cnt; t++) {
                int32_t si = cl->idx[t];
                if (si < 0 || si >= nsv) { fprintf(stderr, "bad sv index\n"); return 3; }
                const unsigned char *sv = pix + (long)si * d;
                int q = 0;
                for (int j = 0; j < d; j++) { int df = (int)xi[j] - (int)sv[j]; q += df * df; }
                s += cl->al[t] * expf(-gamma256 * (float)q);
            }
            dec[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (dec[c] > dec[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```