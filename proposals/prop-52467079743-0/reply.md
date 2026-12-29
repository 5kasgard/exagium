```hypothesis
Family: label-poly2-ridge — a second-order polynomial ridge classifier (quadratic kernel features:
all z-scored pixel products plus linear terms plus bias), fit in closed form with multiclass ridge.
Why it should do well: optdigits is nearly linearly separable after quadratic expansion (poly
kernels historically hit 0.9895 here, krr 0.9916), and closed-form ridge on 2081 features over
2867 samples trains in seconds and is fully deterministic (no RNG, no epochs). The ridge strength
lambda is chosen on the last 20% of train.in only, then refit on all of train.
Export: since inputs are bytes 0..16, every product z_i*z_j takes only 17*17=289 values, so the
whole model distills losslessly (f32) into per-byte tables (64*256*C) and per-pair tables
(2016*289*C), making inference a single pass of table adds: ~21k adds/item, same order as
label-gbdt's 41k Ir/item.
Prediction: >=0.985 dev accuracy at <=50k Ir/item, beating label-gbdt on both axes.
Falsification: if tuning-set accuracy peaks near the linear model's (lambda -> large implies
quadratic terms unhelpful) or dev accuracy lands <=0.9791, the quadratic expansion does not pay.
```

```python
"""label-poly2-ridge: second-order polynomial (quadratic) ridge classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features: z-scored bytes, all i<j products, and a bias column. Multiclass ridge in closed form;
lambda picked on the last 20% of train.in (file order), then refit on all of train.
Weights format: int32 magic 0x50514232, d, C, Q(=17); float32 Tb[d][256][C] (linear byte tables),
T2[P][Q*Q][C] (pair tables, P = d*(d-1)/2, index a*Q+b), bias[C]."""
import json, struct, sys

import numpy as np

Q = 17
MAGIC = 0x50514232
LAMBDAS = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit(Phi, Y, lam):
    G = Phi.T @ Phi
    S, U = np.linalg.eigh(G)
    S = np.maximum(S, 0.0)
    B = Phi.T @ Y
    return U @ ((U.T @ B) / (S[:, None] + lam))


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0.0] = 1.0
    Z = (X - mu) / sd
    I, J = np.triu_indices(d, 1)
    Phi = np.concatenate([Z, Z[:, I] * Z[:, J], np.ones((n, 1))], axis=1)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    m = n - n // 5  # last 20% of file order is the tuning split
    best_lam, best_acc = LAMBDAS[0], -1.0
    Gt = Phi[:m].T @ Phi[:m]
    St, Ut = np.linalg.eigh(Gt)
    St = np.maximum(St, 0.0)
    Bt = Phi[:m].T @ Y[:m]
    UtB = Ut.T @ Bt
    for lam in LAMBDAS:  # ascending: strict improvement keeps the smallest lambda on ties
        Wt = Ut @ (UtB / (St[:, None] + lam))
        pred = np.argmax(Phi[m:] @ Wt, axis=1)
        acc = float((pred == y[m:]).mean())
        if acc > best_acc:
            best_acc, best_lam = acc, lam
    W = fit(Phi, Y, best_lam)
    Wlin, Wpair, wb = W[:d], W[d:-1], W[-1]
    # per-byte linear tables: Tb[j][x][c] = Wlin[j,c] * (x - mu_j) / sd_j
    E = ((np.arange(256)[:, None] - mu[None, :]) / sd[None, :])  # (256, d)
    Tb = (E[:, :, None] * Wlin[None, :, :]).transpose(1, 0, 2)   # (d, 256, C)
    # per-pair tables: T2[p][a*Q+b][c] = Wpair[p,c] * za(a) * zb(b)
    za = (np.arange(Q)[:, None] - mu[I][None, :]) / sd[I][None, :]   # (Q, P)
    zb = (np.arange(Q)[:, None] - mu[J][None, :]) / sd[J][None, :]   # (Q, P)
    ZP = (za[:, :, None] * zb[:, None, :]).transpose(2, 0, 1)        # (P, Q, Q)
    T2 = ZP.reshape(-1, 1) * Wpair.reshape(-1, 1, C)                 # (P, Q*Q, C)
    out = struct.pack("<4i", MAGIC, d, C, Q)
    out += Tb.astype("<f4").tobytes()
    out += T2.astype("<f4").tobytes()
    out += wb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2-ridge inference: ./infer weights.bin in.rec N
 * Reads weights made by train.py (magic 0x50514232: d, C, Q; linear byte tables, pair tables, bias).
 * For each d-byte record: score_c = bias_c + sum_j Tb[j][x_j][c] + sum_{p} T2[p][a*Q+b][c],
 * where p runs over pixel pairs and (a,b) are the two pixel values (clamped to 0..Q-1).
 * Writes one byte per record: the argmax class (first max wins). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x50514232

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
    int32_t h0, hd, hC, hQ;
    memcpy(&h0, wb, 4); memcpy(&hd, wb + 4, 4); memcpy(&hC, wb + 8, 4); memcpy(&hQ, wb + 12, 4);
    if (h0 != MAGIC) { fprintf(stderr, "bad weights magic\n"); return 3; }
    long d = hd, C = hC, Q = hQ;
    if (d < 1 || d > 65536 || C < 1 || C > 256 || Q < 1 || Q > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long P = d * (d - 1) / 2;
    long lin = d * 256 * C, pair = P * Q * Q * C;
    if (nw != 16 + 4L * (lin + pair + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *Tb = (const float *)(wb + 16);
    const float *T2 = Tb + lin;
    const float *bias = T2 + pair;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != d) { fprintf(stderr, "item %ld is %u bytes, not %ld\n", i, k, d); return 3; }
        for (long c = 0; c < C; c++) acc[c] = bias[c];
        for (long j = 0; j < d; j++) {
            const float *t = Tb + (j * 256 + xi[j]) * C;
            for (long c = 0; c < C; c++) acc[c] += t[c];
        }
        long p = 0;
        for (long j1 = 0; j1 < d; j1++) {
            unsigned a = xi[j1]; if (a >= (unsigned)Q) a = (unsigned)Q - 1;
            for (long j2 = j1 + 1; j2 < d; j2++, p++) {
                unsigned b = xi[j2]; if (b >= (unsigned)Q) b = (unsigned)Q - 1;
                const float *t = T2 + (p * Q * Q + (long)a * Q + b) * C;
                for (long c = 0; c < C; c++) acc[c] += t[c];
            }
        }
        unsigned char best = 0;
        for (long c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```