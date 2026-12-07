```hypothesis
AdaBoost with optimized decision stumps (depth-1 trees) on the 14 mixed-type features.
By efficiently evaluating all split points per feature using weighted histograms, it captures
non-linear interactions (e.g., education×occupation) that linear models miss, while inference
remains O(stumps) per item. If dev accuracy ≤0.8524 (label-linear), the Adult task is
predominantly linear or stumps are insufficiently expressive.
```
```python
"""AdaBoost with decision stumps for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 42), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 42
MAX_STUMPS = 200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    d = card["input"]["bytes"]

    y_bin = np.where(y == 0, -1.0, 1.0).astype(np.float64)
    n = len(X)
    split = int(n * 0.8)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y_bin[:split], y_bin[split:]

    def find_best_stump(X_sub, y_sub, w):
        best_err = 1.0
        best = None
        best_pred = None
        for j in range(d):
            vals = X_sub[:, j]
            if types[j] == "ordinal":
                pos_w = np.zeros(256, np.float64)
                neg_w = np.zeros(256, np.float64)
                for v in range(256):
                    mask = (vals == v)
                    if not np.any(mask):
                        continue
                    pos_w[v] = np.sum(w[mask & (y_sub > 0)])
                    neg_w[v] = np.sum(w[mask & (y_sub < 0)])
                pos_cum = np.cumsum(pos_w)
                neg_cum = np.cumsum(neg_w)
                tot_pos, tot_neg = pos_cum[-1], neg_cum[-1]
                for t in range(255):
                    err1 = neg_cum[t] + (tot_pos - pos_cum[t])
                    err2 = pos_cum[t] + (tot_neg - neg_cum[t])
                    if err1 < best_err:
                        best_err = err1
                        best = (j, t, 1)
                    if err2 < best_err:
                        best_err = err2
                        best = (j, t, -1)
            else:
                pos_w = np.zeros(256, np.float64)
                neg_w = np.zeros(256, np.float64)
                for v in range(256):
                    mask = (vals == v)
                    if not np.any(mask):
                        continue
                    pos_w[v] = np.sum(w[mask & (y_sub > 0)])
                    neg_w[v] = np.sum(w[mask & (y_sub < 0)])
                tot_pos, tot_neg = pos_w.sum(), neg_w.sum()
                for v in range(255):
                    if pos_w[v] == 0 and neg_w[v] == 0:
                        continue
                    err1 = (tot_pos - pos_w[v]) + neg_w[v]
                    err2 = (tot_neg - neg_w[v]) + pos_w[v]
                    if err1 < best_err:
                        best_err = err1
                        best = (j, v, 1)
                    if err2 < best_err:
                        best_err = err2
                        best = (j, v, -1)
        if best is None or best_err >= 0.5:
            return None, None, None
        j, th, pol = best
        vals = X_sub[:, j]
        if types[j] == "ordinal":
            pred = np.where(vals <= th, pol, -pol).astype(np.float64)
        else:
            pred = np.where(vals == th, pol, -pol).astype(np.float64)
        return best, best_err, pred

    def train_ada(X_sub, y_sub, max_iter):
        w = np.ones(len(X_sub), np.float64) / len(X_sub)
        stumps = []
        for _ in range(max_iter):
            best, err, pred = find_best_stump(X_sub, y_sub, w)
            if best is None:
                break
            alpha = 0.5 * math.log((1.0 - err) / err)
            stumps.append((best[0], best[1], best[2], alpha))
            w *= np.exp(-alpha * y_sub * pred)
            w /= w.sum()
        return stumps

    stumps_full = train_ada(X_tr, y_tr, MAX_STUMPS)
    if not stumps_full:
        stumps_full = [(0, 0, 1, 0.0)]

    best_k, best_acc = 1, -1.0
    for k in range(1, len(stumps_full) + 1):
        score = np.zeros(len(X_va), np.float64)
        for fj, th, pol, al in stumps_full[:k]:
            if types[fj] == "ordinal":
                score += al * np.where(X_va[:, fj] <= th, pol, -pol)
            else:
                score += al * np.where(X_va[:, fj] == th, pol, -pol)
        pred = np.where(score > 0, 1, 0)
        true = np.where(y_va > 0, 1, 0)
        acc = np.mean(pred == true)
        if acc > best_acc:
            best_acc, best_k = acc, k

    final_stumps = train_ada(X, y_bin, best_k)

    type_bytes = bytes([0 if t == "ordinal" else 1 for t in types])
    out = struct.pack("<I", 0x41444142)
    out += struct.pack("<BHB", d, len(final_stumps), C)
    out += type_bytes
    for fj, th, pol, al in final_stumps:
        out += struct.pack("<BBbf", fj, th, pol, al)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* AdaBoost decision stumps for label tasks: ./infer weights.bin in.rec N */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x41444142) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = wb[4];
    int num_stumps = wb[5] | wb[6] << 8;
    int C = wb[7];
    if (C != 2 || d != 14 || nw < 8 + d + num_stumps * 7) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *types = wb + 8;
    const unsigned char *stumps = wb + 8 + d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double score = 0.0;
        for (int s = 0; s < num_stumps; s++) {
            const unsigned char *st = stumps + s * 7;
            int fj = st[0];
            int th = st[1];
            int pol = (int8_t)st[2];
            float al = *(const float *)(st + 3);
            int xv = xi[fj];
            int pred;
            if (types[fj] == 0) pred = (xv <= th) ? pol : -pol;
            else pred = (xv == th) ? pol : -pol;
            score += al * pred;
        }
        unsigned char cls = (score > 0.0) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```