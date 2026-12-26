```hypothesis
Family: label-quadpca — quadratic PCA discriminant distilled into per-byte lookup tables.
Idea: all linear-in-pixel structure (z-scored byte weights + PCA scores) folds exactly into per-byte
tables; only the P(P+1)/2 products of PCA scores need computing at inference. Train a linear softmax on
[z-scored bytes | PCA scores | their pairwise products] with Adam, then export byte tables T[j][v][c]
and U[j][v][p], the score-to-class head, and the quadratic head.
Why it should do well: quadratic feature interactions capture stroke-coactivation that linear models
miss (poly reached 0.9895 in past runs), while inference is ~64*(C+P) table adds plus ~300*10
mult-adds ≈ 6k instructions/item — far cheaper than label-gbdt (41743) and cheaper than label-mlp16
(8686) at comparable or better accuracy.
Falsified if: dev accuracy stays ≤ label-linear (0.9613), i.e. the quadratic terms add nothing beyond
the per-byte tables; then the family is not worth keeping.
```
```python
"""Quadratic-PCA discriminant for label tasks with fixed-size ordinal byte items (label-quadpca).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features: z-scored bytes, top-P PCA scores of the centered image, and all pairwise products of the
scores. Linear softmax trained with Adam (lr 3e-3, L2 1e-4, batch 64, <=100 epochs). Every feature
linear in the pixels is folded into per-byte float32 tables; only score products are computed in C.
Weights: int32 magic 0x51504331, d, P, C; float32 T[d][256][C] (linear logit tables), U[d][256][P]
(PCA score tables), Ws[P][C], Q[P(P+1)/2][C], B[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, P = 1, 3e-3, 1e-4, 64, 600000, 100, 24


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    Xf = X.astype(np.float64)
    mu = Xf.mean(axis=0)
    Xc = Xf - mu
    cov = (Xc.T @ Xc) / n
    w, V = np.linalg.eigh(cov)              # ascending eigenvalues
    Vp = V[:, -P:][:, ::-1]                 # top-P components, 64 x P
    S = Xc @ Vp                             # n x P scores
    sc = S.std(axis=0)
    sc[sc < 1e-8] = 1.0
    S /= sc
    # pairwise products, order p<=q, idx = p*P - p*(p-1)//2 + (q-p)
    cols = []
    for p in range(P):
        for q in range(p, P):
            cols.append((S[:, p] * S[:, q])[:, None])
    Qfeat = np.concatenate(cols, axis=1)    # n x P(P+1)/2

    # z-scored byte values, one column per byte
    zs = np.empty((n, d), np.float32)
    mus = np.empty(d); sds = np.empty(d)
    for j in range(d):
        m, s = Xf[:, j].mean(), Xf[:, j].std()
        sds[j] = s if s > 0 else 1.0
        mus[j] = m
        zs[:, j] = ((X[:, j].astype(np.float64) - m) / sds[j]).astype(np.float32)

    Z = np.concatenate([zs, S.astype(np.float32), Qfeat.astype(np.float32)], axis=1)
    k = Z.shape[0] and Z.shape[1]
    W1 = np.zeros((k, C), np.float32)
    b1 = np.zeros(C, np.float32)
    mW = np.zeros_like(W1); vW = np.zeros_like(W1)
    mb = np.zeros_like(b1); vb = np.zeros_like(b1)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            z, yy = Z[idx], y[idx]
            Sb = z @ W1 + b1
            Sb = Sb - Sb.max(axis=1, keepdims=True)
            Pr = np.exp(Sb); Pr /= Pr.sum(axis=1, keepdims=True)
            Pr[np.arange(len(yy)), yy] -= 1.0
            g = (Pr / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W1
            gb = g.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W1 -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b1 -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)

    # Fold linear-in-pixel weights into per-byte tables.
    vals = np.arange(256, dtype=np.float64)
    Ez = ((vals[:, None] - mus[None, :]) / sds[None, :]).astype(np.float32)      # 256 x d
    Eu = ((vals[:, None] - mu[None, :]) / sc[None, :]).astype(np.float64)       # 256 x d
    T = np.empty((d, 256, C), np.float32)
    for j in range(d):
        T[j] = Ez[:, j][:, None] * W1[j][None, :]                               # 256 x C
    U = np.empty((d, 256, P), np.float32)
    for j in range(d):
        U[j] = (Eu[:, j][:, None] * Vp.T[j][None, :]).astype(np.float32)        # 256 x P
    Ws = W1[d:d + P].astype(np.float32)                                          # P x C
    Q = W1[d + P:].astype(np.float32)                                            # Qn x C
    Qn = Q.shape[0]
    B = b1.astype(np.float32)

    out = struct.pack("<4i", 0x51504331, d, P, C)
    out += np.ascontiguousarray(T).astype("<f4").tobytes()
    out += np.ascontiguousarray(U).astype("<f4").tobytes()
    out += np.ascontiguousarray(Ws).astype("<f4").tobytes()
    out += np.ascontiguousarray(Q).astype("<f4").tobytes()
    out += B.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Quadratic-PCA discriminant (label-quadpca): ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format (see train.py): int32 magic 0x51504331, d, P, C; float32 T[d][256][C], U[d][256][P],
 * Ws[P][C], Q[P(P+1)/2][C], B[C]. logits = B + sum_j T[j][x_j] + Ws^T s + sum_{p<=q} Q*s_p*s_q,
 * where s = sum_j U[j][x_j]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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
    if (nw < 16 || hd[0] != 0x51504331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d < 1 || d > 65536 || P < 1 || P > 256 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long Qn = (long)P * (P + 1) / 2;
    long want = 16 + 4L * ((long)d * 256 * (C + P) + (long)P * C + Qn * C + C);
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *U = T + (long)d * 256 * C;
    const float *Ws = U + (long)d * 256 * P;
    const float *Q = Ws + (long)P * C;
    const float *B = Q + Qn * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logit = malloc(sizeof(float) * C);
    float *s = malloc(sizeof(float) * P);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) logit[c] = B[c];
        for (int p = 0; p < P; p++) s[p] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *tr = T + ((long)j * 256 + xi[j]) * C;
            const float *ur = U + ((long)j * 256 + xi[j]) * P;
            for (int c = 0; c < C; c++) logit[c] += tr[c];
            for (int p = 0; p < P; p++) s[p] += ur[p];
        }
        for (int p = 0; p < P; p++) {
            float sp = s[p];
            const float *wr = Ws + (long)p * C;
            for (int c = 0; c < C; c++) logit[c] += wr[c] * sp;
        }
        long idx = 0;
        for (int p = 0; p < P; p++) {
            float sp = s[p];
            for (int q = p; q < P; q++, idx++) {
                float v = sp * s[q];
                const float *qr = Q + idx * C;
                for (int c = 0; c < C; c++) logit[c] += qr[c] * v;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logit[c] > logit[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```