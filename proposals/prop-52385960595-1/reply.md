```hypothesis
Family: label-ldaknn — LDA-metric-learned k-nearest-prototype classifier.
Idea: whiten the 64 pixel features by the regularized within-class covariance, project onto the top-9
LDA discriminant directions (max 9 useful dims for 10 classes), then classify by k-NN against a small
set of per-class k-means prototypes (condensed prototypes instead of all 2867 points). On optdigits
this should approach kNN accuracy (which gets 0.9718) at a tiny fraction of the cost: inference is a
9x64 projection plus ~300 9-dim distances (~10k instructions/item vs kNN's 2.2M and gbdt's 42k), and
the discriminant whitening usually beats raw-pixel kNN. Shrinkage, prototype count, and k are chosen
on the tuning split only, then refit on all of train. Failure mode: if LDA-9D projection loses too
much (dev accuracy well below 0.96 or below label-linear), the family does not work here.
```

```python
"""label-ldaknn: LDA-metric k-nearest-prototype classifier for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Pipeline: z-score-free whitening by shrunk within-class covariance (Cholesky), project to top-ncomp
LDA directions, condense each class to nprot k-means prototypes, classify by k-NN (1/d^2 weights).
Hyperparams (shrink, nprot, k) chosen on the last 20% of train.in (file order), then refit on all.
Weights: int32 magic 0x314C444B, d, ncomp, nprot, k; float32 mu[d], A[ncomp*d] (rows = projection),
Zp[nprot*ncomp] (prototypes); uint8 labels[nprot]."""
import json, struct, sys

import numpy as np

SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(Zc, m, rng):
    n = len(Zc)
    idx = np.sort(rng.choice(n, size=min(m, n), replace=False))
    P = Zc[idx].copy()
    if len(P) < m:
        P = np.vstack([P, np.repeat(P[-1:], m - len(P), axis=0)])
    for _ in range(30):
        d2 = ((Zc[:, None, :] - P[None, :, :]) ** 2).sum(-1)
        a = d2.argmin(1)
        newP = P.copy()
        for j in range(m):
            sel = Zc[a == j]
            if len(sel):
                newP[j] = sel.mean(0)
            else:
                far = d2.min(1).argmax()
                newP[j] = Zc[far]
        if np.allclose(newP, P):
            P = newP
            break
        P = newP
    return P


def fit(X, y, C, shrink, nprot):
    d = X.shape[1]
    mu = X.mean(0)
    Sw = np.zeros((d, d))
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) > 1:
            Xc0 = Xc - Xc.mean(0)
            Sw += Xc0.T @ Xc0
    Sw /= len(X)
    Sw += shrink * (np.trace(Sw) / d) * np.eye(d)
    L = np.linalg.cholesky(Sw)
    Y = np.linalg.solve(L, (X - mu).T).T
    m = Y.mean(0)
    Sb = np.zeros((d, d))
    for c in range(C):
        mc = Y[y == c].mean(0)
        v = mc - m
        Sb += len(Y[y == c]) * np.outer(v, v)
    Sb = (Sb + Sb.T) / 2
    w, V = np.linalg.eigh(Sb)
    order = np.argsort(-w)
    A = V[:, order[:min(9, d)]].T @ np.linalg.inv(L)  # rows: projection directions
    A = np.ascontiguousarray(A)
    Z = (X - mu) @ A.T
    rng = np.random.default_rng(SEED)
    protos, labels = [], []
    for c in range(C):
        P = kmeans(Z[y == c], nprot, rng)
        protos.append(P)
        labels += [c] * len(P)
    return mu.astype(np.float64), A, np.vstack(protos), np.array(labels, np.uint8)


def predict(mu, A, Zp, labels, k, X):
    Z = (X - mu) @ A.T
    d2 = ((Z[:, None, :] - Zp[None, :, :]) ** 2).sum(-1)
    kk = min(k, len(Zp))
    idx = np.argsort(d2, axis=1)[:, :kk]
    out = []
    for i in range(len(Z)):
        sc = np.zeros(10)
        for j in idx[i]:
            sc[labels[j]] += 1.0 / (d2[i, j] + 1e-6)
        out.append(int(np.argmax(sc)))
    return np.array(out)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(X)
    ntune = n - n * 4 // 5  # last 20%
    Xtr, ytr, Xtu, ytu = X[:n - ntune], y[:n - ntune], X[n - ntune:], y[n - ntune:]
    best, bestcfg = -1.0, None
    for shrink in (0.01, 0.1):
        for nprot in (15, 30, 60):
            mu, A, Zp, lab = fit(Xtr, ytr, C, shrink, nprot)
            for k in (1, 3, 5):
                acc = float((predict(mu, A, Zp, lab, k, Xtu) == ytu).mean())
                if acc > best:
                    best, bestcfg = acc, (shrink, nprot, k)
    shrink, nprot, k = bestcfg
    mu, A, Zp, lab = fit(X, y, C, shrink, nprot)
    d = X.shape[1]
    ncomp = A.shape[0]
    out = struct.pack("<5i", 0x314C444B, d, ncomp, len(Zp), k)
    out += mu.astype("<f4").tobytes()
    out += A.astype("<f4").tobytes()
    out += Zp.astype("<f4").tobytes()
    out += lab.astype(np.uint8).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ldaknn inference: ./infer weights.bin in.rec N
 * Whiten+project input to ncomp dims, k-NN against prototypes with 1/(d2+eps) class weights.
 * Format: int32 magic 0x314C444B, d, ncomp, nprot, k; f32 mu[d], A[ncomp*d], Zp[nprot*ncomp]; u8 labels[nprot]. */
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

static int32_t i32(const unsigned char *p) {
    int32_t v; memcpy(&v, p, 4); return v;
}
static float f32(const unsigned char *p) {
    float v; memcpy(&v, p, 4); return v;
}

#define MAXK 8
#define MAXC 256

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 20 || i32(w) != 0x314C444B) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = i32(w + 4), ncomp = i32(w + 8), nprot = i32(w + 12), K = i32(w + 16);
    if (d < 1 || ncomp < 1 || ncomp > d || nprot < 1 || K < 1 || K > MAXK) { fprintf(stderr, "bad weights hdr\n"); return 3; }
    long expect = 20 + 4L * (d + (long)ncomp * d + (long)nprot * ncomp) + nprot;
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *mu = w + 20;
    const unsigned char *A = mu + 4L * d;
    const unsigned char *Zp = A + 4L * ncomp * d;
    const unsigned char *lab = Zp + 4L * nprot * ncomp;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * ncomp);
    float *bd = malloc(sizeof(float) * K);
    int *bl = malloc(sizeof(int) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < ncomp; c++) {
            float s = 0.0f;
            const unsigned char *ar = A + 4L * c * d;
            for (int j = 0; j < d; j++) s += f32(ar + 4L * j) * ((float)xi[j] - f32(mu + 4L * j));
            z[c] = s;
        }
        int nb = 0;
        for (int p = 0; p < nprot; p++) {
            const unsigned char *pr = Zp + 4L * (long)p * ncomp;
            float dd = 0.0f;
            for (int c = 0; c < ncomp; c++) { float e = z[c] - f32(pr + 4L * c); dd += e * e; }
            if (nb < K) { bd[nb] = dd; bl[nb] = lab[p]; nb++; }
            else {
                int worst = 0;
                for (int t = 1; t < K; t++) if (bd[t] > bd[worst]) worst = t;
                if (dd < bd[worst]) { bd[worst] = dd; bl[worst] = lab[p]; }
            }
        }
        float sc[MAXC];
        for (int c = 0; c < MAXC; c++) sc[c] = 0.0f;
        for (int t = 0; t < nb; t++) sc[bl[t]] += 1.0f / (bd[t] + 1e-6f);
        unsigned char best = 0;
        for (int c = 1; c < MAXC; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```