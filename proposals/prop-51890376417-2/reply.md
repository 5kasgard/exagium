```hypothesis
Family: label-fm2 — a second-order factorization machine over the card's per-byte features. Each
column gets a learned per-byte linear weight and a per-byte embedding of size r=8; the score is
the sum of linear terms plus the sum of <v_i, v_j> dot products over all 91 column pairs (i<j),
computed exactly via the identity 0.5*(||sum v||^2 - sum ||v||^2) during training and by explicit
pair dots at inference (91 dots x 8 mults ≈ a few thousand Ir/item, below label-gbdt's 7570).
Why it should do well on adult: the gap between label-linear (0.8524) and label-gbdt (0.8664) is
mostly feature interactions (e.g. education x hours, occupation x age); a full pairwise FM captures
exactly those with far fewer parameters than trees. Weight file stays tiny (14*256 + 14*256*8
floats). Failure signature: if interactions beyond pairwise order matter, dev accuracy will land
near label-linear (~0.85) instead of >=0.866; then this family does not beat or cheaply match GBDT.
```
```python
"""label-fm2: second-order factorization machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, full-batch Adam, single process)
Each column j gets a per-byte linear weight L[j][v] and a per-byte embedding E[j][v][:] (r dims).
score(x) = b + sum_j L[j][x_j] + sum_{i<j} <E[i][x_i], E[j][x_j]>  (all C(d,2) column pairs).
Weights format: int32 magic 0x314D4641 ("AFM1"), d, r, reserved 0; float32 L[d][256], b, E[d][256][r]."""
import json, struct, sys

import numpy as np

R, EPOCHS, LR, WD, SEED = 8, 800, 0.08, 1e-6, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(X)
    rng = np.random.default_rng(SEED)
    L = np.zeros((d, 256))
    b = 0.0
    E = rng.normal(0.0, 0.05, (d, 256, R))
    cols = np.arange(d)
    Xc = [X[:, j] for j in range(d)]
    # Adam state over [L, b, E]
    P = [L, np.array([b]), E]
    M = [np.zeros_like(p) for p in P]
    V = [np.zeros_like(p) for p in P]
    t = 0
    for _ in range(EPOCHS):
        Vemb = E[cols[None, :], X]            # (n, d, R)
        S = Vemb.sum(axis=1)                  # (n, R)
        sq = (Vemb * Vemb).sum(axis=(1, 2))
        lin = L[cols, X].sum(axis=1)          # (n, d) -> (n,)
        s = lin + 0.5 * ((S * S).sum(axis=1) - sq) + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        gP = [np.empty_like(L), np.array([g.sum()]), np.empty_like(E)]
        for j in range(d):
            gP[0][j] = np.bincount(Xc[j], weights=g, minlength=256)
        A = g[:, None, None] * (S[:, None, :] - Vemb)   # d inter / d v_j = g*(S - v_j)
        for j in range(d):
            for rr in range(R):
                gP[2][j, :, rr] = np.bincount(Xc[j], weights=A[:, j, rr], minlength=256)
        gP[0] += WD * L
        gP[2] += WD * E
        t += 1
        for i in range(3):
            M[i] = 0.9 * M[i] + 0.1 * gP[i]
            V[i] = 0.999 * V[i] + 0.001 * gP[i] * gP[i]
            P[i] -= LR * (M[i] / (1 - 0.9 ** t)) / (np.sqrt(V[i] / (1 - 0.999 ** t)) + 1e-8)
    L, barr, E = P[0], P[1], P[2]
    out = struct.pack("<4i", 0x314D4641, d, R, 0)
    out += L.astype("<f4").tobytes() + barr.astype("<f4").tobytes() + E.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fm2 inference: ./infer weights.bin in.rec N
 * score(x) = b + sum_j L[j][x_j] + sum_{i<j} <E[i][x_i], E[j][x_j]>; class = score > 0 ? 1 : 0.
 * Weights: int32 magic 0x314D4641, d, r, reserved; float32 L[d][256], b, E[d][256][r]. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x314D4641) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], r = hd[2];
    if (d < 1 || d > 256 || r < 1 || r > 64 ||
        nw != 16 + 4L * ((long)d * 256 + 1 + (long)d * 256 * r)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *L = (const float *)(hd + 4);
    float bs = L[(long)d * 256];
    const float *E = L + (long)d * 256 + 1;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = bs;
        for (int j = 0; j < d; j++) score += L[(long)j * 256 + xi[j]];
        for (int a = 0; a < d - 1; a++) {
            const float *va = E + ((long)a * 256 + xi[a]) * r;
            for (int b = a + 1; b < d; b++) {
                const float *vb = E + ((long)b * 256 + xi[b]) * r;
                float dot = 0.0f;
                for (int t = 0; t < r; t++) dot += va[t] * vb[t];
                score += dot;
            }
        }
        unsigned char cls = score > 0.0f ? 1 : 0;
        unsigned char rec[5] = {1, 0, 0, 0, cls};
        fwrite(rec, 1, 5, stdout);
    }
    return 0;
}
```