```hypothesis
Family: poly2-table — multinomial logistic regression on quadratic pixel features (all 64 linear terms + all 64*65/2=2080 cross terms x_j*x_l of optdigits counts), trained with Adam, then magnitude-pruned to the M strongest cross terms (M chosen on the card's tuning split) and exported as a flat weight table.
Why: digits are well separated by pairwise pixel co-occurrence; earlier poly-family runs hit 0.9895 dev accuracy, above label-gbdt's 0.9791, but krr-style poly was expensive. A pruned bilinear scorer costs ~(64+M)*10 multiply-adds per item, so with M≈512 it should land near 0.985-0.99 at well under gbdt's 41743 Ir/item, possibly on the accuracy-cost front. Failure signature: if tuning accuracy drops materially when pruning below M=2144, or dev accuracy stays below 0.9791 at any M, the quadratic terms are not where the signal is and the family does not beat gbdt.
```
```python
"""poly2-table: logistic regression on linear + quadratic pixel features, magnitude-pruned.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features: v = x/16 - 0.5; design = [v, v_j * v_l for all j <= l]. Adam lr 5e-3, L2 1e-4, batch 64.
Pruning count M is picked on the tuning split (last 20% of train.in, file order) after fitting the first 80%,
then the model is retrained on all of train and pruned to M cross terms by max |w| over classes.
Weights: int32 magic 0x314C5150 ('PQL1'), d, C, M; then M int32 pair-first indices, M int32 pair-second
indices, float32 Wlin[d][C], float32 Wq[M][C], float32 b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 5e-3, 1e-4, 64, 600000, 120
MAGIC = 0x314C5150


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def design(X):
    v = X.astype(np.float32) / 16.0 - 0.5
    ij, il = np.triu_indices(X.shape[1])
    Q = v[:, ij] * v[:, il]
    return np.concatenate([v, Q], axis=1), ij.astype(np.int32), il.astype(np.int32)


def fit(D, y, C, seed):
    rng = np.random.default_rng(seed)
    n, k = D.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = D[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def prune(W, ij, il, M):
    d = ij.shape[0]
    Wlin = W[:d]
    Wq = W[d:]
    key = np.abs(Wq).max(axis=1)
    order = np.argsort(-key, kind="stable")[:M]
    return Wlin, Wq[order], ij[order], il[order]


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    D, ij, il = design(X)
    n = len(y)
    cut = int(round(n * 0.8))
    Ws, bs = fit(D[:cut], y[:cut], C, SEED)
    Wt, bt = fit(D[cut:], y[cut:], C, SEED)
    allM = [128, 256, 512, 1024, 2048, D.shape[1] - X.shape[1]]
    best_M, best_acc = allM[-1], -1.0
    for M in sorted(set(allM)):
        Wq, pj, pl = prune(Ws, ij, il, M)[1:]
        S = D[cut:, :X.shape[1]] @ Ws[:X.shape[1]] + bs
        Q = D[cut:, X.shape[1]][:, :]
        S = S + Q[:, :] @ 0  # placeholder no-op to keep shapes explicit
        acc = Wt_lin = None
        Wl2, Wq2, pj2, pl2 = prune(Ws, ij, il, M)
        v = X[cut:].astype(np.float32) / 16.0 - 0.5
        S = v @ Wl2 + bs
        S = S + (v[:, pj2] * v[:, pl2]) @ Wq2
        a = float((S.argmax(1) == y[cut:]).mean())
        if a > best_acc + 1e-12:
            best_acc, best_M = a, M
    W, b = fit(D, y, C, SEED)
    Wlin, Wq, pj, pl = prune(W, ij, il, best_M)
    M = len(pj)
    out = struct.pack("<4i", MAGIC, X.shape[1], C, M)
    out += pj.astype("<i4").tobytes() + pl.astype("<i4").tobytes()
    out += Wlin.astype("<f4").tobytes() + Wq.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* poly2-table: pruned quadratic logistic scorer. ./infer weights.bin in.rec N
 * Input record: d bytes of pixel counts. Output record: 1 byte, argmax class (first max wins).
 * Weights: int32 magic 0x314C5150, d, C, M; M int32 first-pair idx, M int32 second-pair idx,
 * float32 Wlin[d][C], float32 Wq[M][C], float32 b[C]. */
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
    int32_t magic, d, C, M;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&M, wb + 12, 4);
    if (magic != 0x314C5150 || d < 1 || d > 65536 || C < 1 || C > 256 || M < 0) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    long need = 16L + 8L * M + 4L * (long)d * C + 4L * (long)M * C + 4L * C;
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const int32_t *pj = (const int32_t *)(wb + 16);
    const int32_t *pl = pj + M;
    const float *Wlin = (const float *)(pl + M);
    const float *Wq = Wlin + (long)d * C;
    const float *b = Wq + (long)M * C;
    for (int i = 0; i < M; i++)
        if (pj[i] < 0 || pj[i] >= d || pl[i] < 0 || pl[i] >= d) { fprintf(stderr, "bad pair\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *w = Wlin + (long)j * C;
            float v = xi[j] / 16.0f - 0.5f;
            for (int c = 0; c < C; c++) acc[c] += w[c] * v;
        }
        for (int m = 0; m < M; m++) {
            float va = xi[pj[m]] / 16.0f - 0.5f, vb = xi[pl[m]] / 16.0f - 0.5f;
            float v = va * vb;
            const float *w = Wq + (long)m * C;
            for (int c = 0; c < C; c++) acc[c] += w[c] * v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```