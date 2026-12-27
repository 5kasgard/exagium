```hypothesis
Family: logmix-ngram — a log-linear mixture of exact suffix count n-gram experts (orders 1..12).
score(c) = sum_L w[L] * log((cnt_L(c | last L bytes)+0.5)/(tot_L+0.5*C)); contexts are FNV-1a-64 hashed
into open-addressed tables. The weight vector is picked from a small fixed grid (uniform, geometric,
band, single-order) by accuracy on the card's tuning split (last 20% of train.in, file order), then all
tables are rebuilt on all of train.
Why it should do well: exact n-gram counting is the strongest known signal here (ngram 0.4998, KN 0.5157);
mixing suffix orders in log space with tuned weights fixes the single-order length trade-off that KN's
fixed interpolation targets, and inference is ~78 byte-hashes + ~800 adds per item, so cost should be a
few thousand I/item — far below ngram's 40k. Disconfirming result: tuned mixture dev accuracy at or below
KN (0.5157) minus one standard error with no cost advantage — then the mixture adds nothing over
interpolated KN and the family should be dropped.
```

```python
"""logmix-ngram: log-linear mixture of exact suffix count n-gram experts for label tasks with
fixed-size byte items.  python3 -s -P train.py card.json train.in train.key weights.bin
score(c) = sum_L w[L] * log((cnt_L(c | last L bytes)+a)/(tot_L+a*C)), a = 0.5.
Orders 1..12 are FNV-1a-64 hashed into open-addressed tables (empty slot key == 0, stored keys
have the top bit set).  The weight vector is chosen on the card's tuning split (last 20% of
train.in in file order) from a fixed grid; tables are then rebuilt on all of train.
Deterministic: no RNG, no threads.
Weights file: int32 magic 0x584D474E, d, n_orders, C; float64 w[n_orders]; then per order
int64 cap, uint64 keys[cap], uint16 cnt[cap*C]."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x584D474E
MAXO = 12
ALPHA = 0.5


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fnv(b):
    h = 0xcbf29ce484222325
    for x in b:
        h = ((h ^ x) * 0x100000001b1) & 0xFFFFFFFFFFFFFFFF
    return h | 0x8000000000000000


def build_dicts(X, y, D, C):
    ds = [None] + [dict() for _ in range(MAXO)]
    for row, lab in zip(X, y):
        b = bytes(row)
        for L in range(1, min(MAXO, D) + 1):
            h = fnv(b[D - L:])
            e = ds[L].get(h)
            if e is None:
                ds[L][h] = e = [0] * C
            e[lab] += 1
    return ds


def main():
    card = json.load(open(sys.argv[1]))
    D = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    LOGC = [math.log(c + ALPHA) for c in range(C)]

    ntr = (n * 4) // 5
    ds = build_dicts(X[:ntr], y[:ntr], D, C)
    LT = [math.log(t + ALPHA * C) for t in range(ntr + 2)]

    # per tuning item: sparse (order, class, log-contribution) triplets
    Xt, yt = X[ntr:], y[ntr:]
    feats = []
    for i in range(len(Xt)):
        b = bytes(Xt[i])
        ls, cs, vs = [], [], []
        for L in range(1, min(MAXO, D) + 1):
            e = ds[L].get(fnv(b[D - L:]))
            if e:
                tot = sum(e)
                lt = LT[tot] if tot < len(LT) else math.log(tot + ALPHA * C)
                for c in range(C):
                    if e[c]:
                        ls.append(L); cs.append(c); vs.append(LOGC[c] - lt)
        feats.append((np.array(ls, np.int64), np.array(cs, np.int64),
                      np.array(vs, np.float64)))

    vecs = [("ones", [1.0] * MAXO),
            ("geom_desc", [0.85 ** i for i in range(MAXO)]),
            ("geom_asc", [0.85 ** (MAXO - 1 - i) for i in range(MAXO)]),
            ("bell", [0.2, 0.4, 0.7, 0.9, 1.0, 1.0, 0.9, 0.7, 0.5, 0.3, 0.2, 0.1])]
    for lo, hi in [(2, 8), (3, 10), (2, 6), (4, MAXO), (1, 6)]:
        v = [0.0] * MAXO
        for L in range(lo, min(hi, MAXO) + 1):
            v[L - 1] = 1.0
        vecs.append(("range%d-%d" % (lo, hi), v))
    for L in range(1, MAXO + 1):
        v = [0.0] * MAXO
        v[L - 1] = 1.0
        vecs.append(("only%d" % L, v))

    best_acc, best_w, best_name = -1.0, vecs[0][1], vecs[0][0]
    for name, w in vecs:
        wv = np.array(w, np.float64)
        correct = 0
        for i, (ls, cs, vs) in enumerate(feats):
            if len(ls) == 0:
                pred = 0
            else:
                m = wv[ls - 1]
                s = np.bincount(cs, weights=m * vs, minlength=C)
                pred = int(s.argmax())
            if pred == yt[i]:
                correct += 1
        acc = correct / max(1, len(Xt))
        if acc > best_acc:
            best_acc, best_w, best_name = acc, w, name
    sys.stderr.write("tuning: %s acc=%.4f\n" % (best_name, best_acc))

    ds_all = build_dicts(X, y, D, C)
    out = struct.pack("<4i", MAGIC, D, MAXO, C)
    out += struct.pack("<%dd" % MAXO, *best_w)
    for L in range(1, MAXO + 1):
        d = ds_all[L]
        cap = 4
        while cap < 2 * len(d) + 2:
            cap <<= 1
        keys = np.zeros(cap, np.uint64)
        cnts = np.zeros((cap, C), np.uint16)
        for h, e in d.items():  # dict order is insertion order: deterministic
            i = h & (cap - 1)
            while keys[i]:
                i = (i + 1) & (cap - 1)
            keys[i] = h
            cnts[i] = e
        out += struct.pack("<q", cap) + keys.astype("<u8").tobytes() + cnts.astype("<u2").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* logmix-ngram: ./infer weights.bin in.rec N
 * score(c) = sum_L w[L] * log((cnt+0.5)/(tot+0.5*C)) over hashed suffix n-gram tables;
 * output record = 1 byte, argmax class (first max wins).  Weights format: see train.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAGIC 0x584D474E
#define ALPHA 0.5f
#define MAXN 32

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

static uint64_t fnv(const unsigned char *b, int n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b1ULL; }
    return h | 0x8000000000000000ULL;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, NO, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&NO, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != MAGIC || d < 1 || d > 4096 || C < 1 || C > 256 || NO < 1 || NO > MAXN) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    if (nw < 16 + 8L * NO) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *W = (const double *)(wb + 16);
    long off = 16 + 8L * NO;
    const uint64_t *keys[MAXN]; const uint16_t *cnts[MAXN]; int64_t caps[MAXN];
    for (int j = 0; j < NO; j++) {
        if (off + 8 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int64_t cap; memcpy(&cap, wb + off, 8); off += 8;
        if (cap < 4 || (cap & (cap - 1)) || off + cap * (8 + 2L * C) > nw) {
            fprintf(stderr, "bad weights size\n"); return 3;
        }
        keys[j] = (const uint64_t *)(wb + off); off += 8L * cap;
        cnts[j] = (const uint16_t *)(wb + off); off += 2L * C * cap;
        caps[j] = cap;
    }
    if (off != nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    float logc[256];
    for (int c = 0; c < C; c++) logc[c] = logf((float)c + ALPHA);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = 0.0f;
        for (int j = 0; j < NO; j++) {
            int L = j + 1;
            if (L > d) continue;
            uint64_t h = fnv(xi + d - L, L);
            uint64_t mask = (uint64_t)caps[j] - 1, idx = h & mask;
            while (keys[j][idx] && keys[j][idx] != h) idx = (idx + 1) & mask;
            if (keys[j][idx] == h) {
                const uint16_t *e = cnts[j] + (size_t)idx * C;
                uint32_t tot = 0;
                for (int c = 0; c < C; c++) tot += e[c];
                float lt = logf((float)tot + ALPHA * (float)C), wl = (float)W[j];
                for (int c = 0; c < C; c++)
                    if (e[c]) s[c] += wl * (logc[c] - lt);
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```