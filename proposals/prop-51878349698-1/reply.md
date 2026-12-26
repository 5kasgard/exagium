```hypothesis
Family: label-rbfsvm — a one-vs-one RBF-kernel SVM (L2-loss dual, deterministic coordinate
ascent, no RNG). Pixels are scaled by 1/16 and a constant-free RBF kernel with gamma=1/64 is
used; the cost C is picked from a small grid on the card's tuning split, then pairs are
retrained on all of train. RBF kernels handle the digit classes' curved, low-dimensional
manifold structure far better than linear or table models, and published optdigits results put
RBF SVMs at ~0.98-0.99, above label-gbdt's 0.9791. Inference stores only support vectors and
per-pair sparse coefficients; kernel values over the shared SV set are computed once per item,
so cost is O(NSV*d) exps plus sparse dots — a few times gbdt's Ir/item but still well under
1 ms/item. Failure signal: if tuning-split-selected SVM accuracy on dev lands at or below
0.9791 (i.e., no better than label-gbdt), or NSV blows up so ns/item exceeds, say, 50k, the
family does not pay for itself here.
```

```python
"""RBF-kernel one-vs-one SVM for label tasks with fixed-size byte items (L2-loss dual,
coordinate ascent, fully deterministic: no RNG, no threading).
python3 -s -P train.py card.json train.in train.key weights.bin
Pixels scaled by 1/16; RBF gamma = 1/64. Cost C is chosen from a small grid on the card's
tuning split (last 20% of train.in in file order), then all pairs are retrained on all of
train. Weights: magic "KSV1" (4 bytes), int32 d, C, NSV, float32 gamma; NSV raw uint8 support
vector rows of d bytes; then per pair (a<b) in lexicographic order: int32 m, m int32 indices
into the SV table, m float32 coefficients (alpha * y)."""
import json, struct, sys

import numpy as np

GAMMA = 1.0 / 64.0
ALPHA_TOL = 1e-4
GRID = (0.3, 1.0, 3.0, 10.0, 30.0)
PASSES = 40


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def solve_pair(Ksub, yb, cost):
    """L2-loss SVC dual: min 0.5 a'Qa - sum a, Q_ij = y_i y_j (K_ij + [i=j]/(2C)), 0<=a<=C."""
    m = len(yb)
    diag = Ksub.diagonal().copy() + 1.0 / (2.0 * cost)
    alpha = np.zeros(m)
    G = np.zeros(m)  # G = Ksub @ (alpha * yb);  margin_i = y_i * G_i
    for _ in range(PASSES):
        maxd = 0.0
        for i in range(m):
            grad = yb[i] * G[i] + alpha[i] / (2.0 * cost) - 1.0
            a_new = min(max(alpha[i] - grad / diag[i], 0.0), cost)
            d = a_new - alpha[i]
            if d != 0.0:
                alpha[i] = a_new
                G += d * yb[i] * Ksub[i]
                if abs(d) > maxd:
                    maxd = abs(d)
        if maxd < 1e-8:
            break
    return alpha


def train_pairs(y, K, ncls, mask, cost):
    """Train all one-vs-one pairs on the rows where mask is true. Returns list of
    (a, b, global_indices, coefficients alpha*y)."""
    pairs = []
    for a in range(ncls):
        for b in range(a + 1, ncls):
            I = np.where(mask & ((y == a) | (y == b)))[0]
            if len(I) == 0:
                pairs.append((a, b, I, np.zeros(0)))
                continue
            yb = np.where(y[I] == a, 1.0, -1.0)
            al = solve_pair(K[np.ix_(I, I)], yb, cost)
            keep = al > ALPHA_TOL
            pairs.append((a, b, I[keep], al[keep] * yb[keep]))
    return pairs


def kernel_rows(Xv, Xs, x2v, x2s):
    sq = x2v[:, None] + x2s[None, :] - 2.0 * (Xv @ Xs.T)
    np.maximum(sq, 0.0, out=sq)
    return np.exp(-GAMMA * sq)


def predict(Xv, Xtr, x2v, x2tr, pairs, ncls):
    Kv = kernel_rows(Xv, Xtr, x2v, x2tr)
    votes = np.zeros((len(Xv), ncls), dtype=np.int64)
    for a, b, I, co in pairs:
        if len(I) == 0:
            continue
        dec = Kv[:, I] @ co
        rows = np.arange(len(Xv))
        votes[rows[dec > 0], a] += 1
        votes[rows[dec <= 0], b] += 1
    return votes.argmax(axis=1)  # ties -> smallest class


def main():
    card = json.load(open(sys.argv[1]))
    d = int(card["input"]["bytes"])
    ncls = int(card["classes"])
    Xu = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = Xu.astype(np.float64) / 16.0
    n = len(y)
    x2 = (X * X).sum(1)

    # full training kernel, computed once
    sq = x2[:, None] + x2[None, :] - 2.0 * (X @ X.T)
    np.maximum(sq, 0.0, out=sq)
    K = np.exp(-GAMMA * sq)

    # tune C on the card's tuning split: last 20% of train.in in file order
    ntr = n - n // 5
    mask_tr = np.zeros(n, dtype=bool)
    mask_tr[:ntr] = True
    best, best_cost = -1.0, GRID[0]
    for cost in GRID:
        pairs = train_pairs(y, K, ncls, mask_tr, cost)
        pred = predict(X[ntr:], X[:ntr], x2[ntr:], x2[:ntr], pairs, ncls)
        acc = float((pred == y[ntr:]).mean())
        if acc > best:
            best, best_cost = acc, cost

    # final training on all of train
    mask_all = np.ones(n, dtype=bool)
    pairs = train_pairs(y, K, ncls, mask_all, best_cost)

    # collect the support-vector table (deduped, insertion order = deterministic)
    sv_index = {}
    sv_rows = []
    for a, b, I, co in pairs:
        for i in I:
            key = Xu[i].tobytes()
            if key not in sv_index:
                sv_index[key] = len(sv_rows)
                sv_rows.append(Xu[i])

    out = struct.pack("<4siii", b"KSV1", d, ncls, len(sv_rows))
    out += struct.pack("<f", GAMMA)
    out += b"".join(sv_rows) if sv_rows else b""
    for a, b, I, co in pairs:
        idx = np.array([sv_index[Xu[i].tobytes()] for i in I], dtype=np.int32)
        out += struct.pack("<i", len(idx))
        out += idx.astype("<i4").tobytes()
        out += co.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* RBF one-vs-one SVM: ./infer weights.bin in.rec N
 * Weights (see train.py): "KSV1", int32 d, C, NSV, float32 gamma, NSV*d raw uint8 SV rows,
 * then per pair (a<b): int32 m, m int32 SV indices, m float32 coefs. For each item the
 * kernel value to every SV is computed once, then each pair's decision is a sparse dot;
 * vote majority, ties -> smallest class. Output: one byte per item (the digit). */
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
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "KSV1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, C, NSV; float gamma;
    memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&NSV, wb + 12, 4); memcpy(&gamma, wb + 16, 4);
    if (d < 1 || d > 65536 || C < 1 || C > 256 || NSV < 0) { fprintf(stderr, "bad header\n"); return 3; }
    long P = (long)C * (C - 1) / 2;
    size_t off = 20 + (size_t)NSV * d;
    if (nw < (long)off) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *sv = wb + 20;
    /* pre-parse the pair blocks, validating bounds */
    int32_t *pm = malloc(sizeof(int32_t) * (P ? P : 1));
    const int32_t **pidx = malloc(sizeof(int32_t *) * (P ? P : 1));
    const float **pcf = malloc(sizeof(float *) * (P ? P : 1));
    for (long p = 0; p < P; p++) {
        if (off + 4 > (size_t)nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t m; memcpy(&m, wb + off, 4); off += 4;
        if (m < 0 || off + (size_t)m * 12 > (size_t)nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        const int32_t *ix = (const int32_t *)(wb + off); off += (size_t)m * 4;
        const float *cf = (const float *)(wb + off); off += (size_t)m * 4;
        for (int32_t i = 0; i < m; i++) if (ix[i] < 0 || ix[i] >= NSV) { fprintf(stderr, "bad SV index\n"); return 3; }
        pm[p] = m; pidx[p] = ix; pcf[p] = cf;
    }
    if (off != (size_t)nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    /* per-SV squared norms */
    double *sss = malloc(sizeof(double) * (NSV ? NSV : 1));
    for (int32_t s = 0; s < NSV; s++) {
        double t = 0.0;
        for (int j = 0; j < d; j++) { double v = sv[(size_t)s * d + j]; t += v * v; }
        sss[s] = t;
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *kv = malloc(sizeof(double) * (NSV ? NSV : 1));
    int *votes = malloc(sizeof(int) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double itsq = 0.0;
        for (int j = 0; j < d; j++) { double v = xi[j]; itsq += v * v; }
        for (int32_t s = 0; s < NSV; s++) {
            const unsigned char *r = sv + (size_t)s * d;
            double dot = 0.0;
            for (int j = 0; j < d; j++) dot += (double)xi[j] * r[j];
            double sq = itsq - 2.0 * dot + sss[s];
            if (sq < 0.0) sq = 0.0;
            kv[s] = exp(-(double)gamma * sq);
        }
        memset(votes, 0, sizeof(int) * C);
        long p = 0;
        for (int a = 0; a < C; a++)
            for (int b = a + 1; b < C; b++, p++) {
                double dec = 0.0;
                int32_t m = pm[p];
                const int32_t *ix = pidx[p]; const float *cf = pcf[p];
                for (int32_t t = 0; t < m; t++) dec += (double)cf[t] * kv[ix[t]];
                if (dec > 0.0) votes[a]++; else votes[b]++;
            }
        int best = 0;
        for (int c = 1; c < C; c++) if (votes[c] > votes[best]) best = c;
        unsigned char cls = (unsigned char)best;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&cls, 1, 1, stdout);
    }
    return 0;
}
```