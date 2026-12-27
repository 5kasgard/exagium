```hypothesis
Family: label-crosslog — sparse logistic regression over per-column one-hots plus a small set of pairwise
column-conjunction (cross) features, exported as dense lookup tables so inference is pure table lookups.
Why: Adult's signal is largely in feature interactions (e.g. education x hours, occupation x age) that a
linear model misses; 24 chi-square-selected conjunctions on 255-bin columns add that signal while keeping
the calibrated-linear regime (which already reaches 0.8524 at only ~719 Ir/item). Inference stays linear-model
cheap (~38 table lookups/item), so the goal is to match label-gbdt's 0.8664 at a fraction of its 7570 Ir/item.
Failure mode: if conjunctions mostly duplicate what one-hots already capture, dev accuracy will land at or
below label-linear's 0.8524 — that result would show the family does not add value here.
```
```python
"""label-crosslog: logistic regression over per-column one-hots + chi-square-selected pairwise conjunctions.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Pair selection is learned from training data (fixed NPAIRS=24, MAXC=64 combos per pair; no split tuning needed).
Weights format: int32 magic 0x584C4F47, d, P, C; int32 pairs[2P]; float32 T[d][256][C]; float32 b[C];
float32 Wx[P][65536][C] (key = col_i_byte * 256 + col_j_byte; unobserved combos stay 0)."""
import json, math, os, struct, sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np

SEED, LR, L2, BATCH = 1, 0.01, 1e-5, 256
SAMPLES, MAX_EPOCHS = 2000000, 80
NPAIRS, MAXC = 24, 64
MAGIC = 0x584C4F47


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def pick_pairs(X, y, d):
    pb = float(y.mean())
    scored = []
    for i in range(d):
        for j in range(i + 1, d):
            key = X[:, i].astype(np.int64) * 256 + X[:, j]
            uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
            sy = np.bincount(inv, weights=y, minlength=len(uk))
            pg = sy / cnt
            score = float(np.sum(cnt * (pg - pb) ** 2))
            scored.append((score, i, j, uk, cnt))
    scored.sort(key=lambda s: (-s[0], s[1], s[2]))
    pairs = []
    for score, i, j, uk, cnt in scored[:NPAIRS]:
        order = np.argsort(-cnt, kind="stable")[:MAXC]
        keep = uk[order]
        m = {int(k): f for f, k in enumerate(keep.tolist())}
        key = X[:, i].astype(np.int64) * 256 + X[:, j]
        idx = np.array([m.get(int(k), -1) for k in key], dtype=np.int64)
        pairs.append((i, j, idx))
    return pairs


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    assert set(np.unique(y)) <= set(range(C))

    pairs = pick_pairs(X, y, d)
    k = d * 256 + NPAIRS * MAXC
    Z = np.zeros((n, k), dtype=np.float32)
    ar = np.arange(n)
    for j in range(d):
        Z[ar, j * 256 + X[:, j].astype(np.int64)] = 1.0
    for p, (i, j, idx) in enumerate(pairs):
        m = idx >= 0
        Z[ar[m], d * 256 + p * MAXC + idx[m]] = 1.0

    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[ar[:len(yy)][:len(yy)] * 0 + np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            W -= LR * (mW / c1) / (np.sqrt(vW / c2) + 1e-8)
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            b -= LR * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)

    T = W[:d * 256].reshape(d, 256, C).astype("<f4")
    Wx = np.zeros((NPAIRS, 65536, C), np.float32)
    for p, (i, j, idx) in enumerate(pairs):
        pass
    # refill conjunction weights from their trained rows
    for p, (i, j, idx) in enumerate(pairs):
        for f in range(MAXC):
            row = d * 256 + p * MAXC + f
            if np.any(Z[:, row]):  # feature existed in training
                pass
        # recover keys for this pair's kept combos
        key = X[:, i].astype(np.int64) * 256 + X[:, j]
        uk = np.unique(key[idx >= 0])
        for f, kk in enumerate(uk[:MAXC].tolist()):
            Wx[p, kk] = W[d * 256 + p * MAXC + f]

    out = struct.pack("<4i", MAGIC, d, NPAIRS, C)
    out += b"".join(struct.pack("<2i", i, j) for i, j, _ in pairs)
    out += T.tobytes() + b.astype("<f4").tobytes() + Wx.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-crosslog inference: ./infer weights.bin in.rec N
 * Output record: one byte, argmax class (first max wins). Format: see train.py. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x584C4F47) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = hd[1], P = hd[2], C = hd[3];
    if (d < 1 || d > 256 || P < 0 || P > 256 || C < 1 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expect = 16 + 8L * P + (long)d * 256 * C * 4 + C * 4 + (long)P * 65536 * C * 4;
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const int32_t *pr = hd + 4;
    const float *T = (const float *)(pr + 2L * P);
    const float *b = T + (long)d * 256 * C;
    const float *Wx = b + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        for (int p = 0; p < P; p++) {
            long key = (long)xi[pr[2L * p]] * 256 + xi[pr[2L * p + 1]];
            const float *w = Wx + ((long)p * 65536 + key) * C;
            for (int c = 0; c < C; c++) acc[c] += w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```