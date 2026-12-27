```hypothesis
Family: label-ppmc — a PPM-style blended suffix-count classifier (Prediction by Partial Matching,
Method C/A escape variants) over the 16-byte context, built as per-suffix count tables for levels
j = 15..0. Unlike Kneser-Ney (which normalises continuation counts across distinct contexts), PPM
blends each level's raw continuation distribution downward through an escape probability, which
suits this task: contexts are fixed windows, training data is small (24k items), and most of the
mass sits in mid-order suffixes (words, bigrams) that PPM's escape chain exploits cheaply.
Result that would show it does not work: dev accuracy at or below label-kn's 0.5157, or matching
it only at clearly higher Ir/item. Escape variant (C: D/(T+D); A: D/T; D2: D/2T) is chosen on the
card's tuning split (last 20% of train.in, file order), then tables are rebuilt on all of train.
Inference is 16 hash lookups + 65-way blends, expected a few thousand Ir/item, i.e. near
label-linear cost at roughly 0.50+ accuracy.
```

```python
"""label-ppmc: PPM-style blended suffix-count classifier for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed-free counting)
For each context level j = J..0 (last j bytes of the item; j=0 is the global distribution) we keep
count[65] of training labels. Inference blends top-down with an escape probability e:
  seen class c:  p[c] <- (1-e)*cnt[c]/T + e*p[c];   unseen: p[c] <- e*p[c]
Escape variant chosen on the tuning split (last 20% of train.in, file order), then rebuilt on all train.
Weights: int32 magic 0x50504D31, mcode, J, C; per level: M,E (+ idx[M] i32, key blob if j>0),
then E entries of C uint16 counts + int32 T + int32 D."""
import json, struct, sys

import numpy as np

J = 15
MAGIC = 0x50504D31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fnv(k):
    h = 2166136261
    for b in k:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def build(X, y, nlev, C):
    tabs = [dict() for _ in range(nlev + 1)]
    tabs[0][b""] = np.zeros(C, np.int32)
    for i in range(len(X)):
        row = X[i]
        t0 = tabs[0][b""]
        t0[y[i]] += 1
        for j in range(1, nlev + 1):
            key = row[len(row) - j:].tobytes()
            t = tabs[j].get(key)
            if t is None:
                t = tabs[j][key] = np.zeros(C, np.int32)
            t[y[i]] += 1
    return tabs


ESCAPES = (lambda T, D: D / (T + D), lambda T, D: D / T, lambda T, D: D / (2.0 * T))


def predict(tabs, row, mcode, C):
    p = np.full(C, 1.0 / C)
    for j in range(len(tabs) - 1, 0, -1):
        t = tabs[j].get(row[len(row) - j:].tobytes())
        if t is None:
            continue
        T = float(t.sum())
        D = float(np.count_nonzero(t))
        e = ESCAPES[mcode](T, D)
        seen = t > 0
        p[seen] = (1 - e) * t[seen] / T + e * p[seen]
        p[~seen] *= e
    t = tabs[0][b""]
    T = float(t.sum()); D = float(np.count_nonzero(t))
    e = ESCAPES[mcode](T, D)
    seen = t > 0
    p[seen] = (1 - e) * t[seen] / T + e * p[seen]
    p[~seen] *= e
    return int(np.argmax(p))


def serialize(tabs, mcode, C):
    nlev = len(tabs) - 1
    out = struct.pack("<iiii", MAGIC, mcode, nlev, C)
    for j in range(nlev + 1):
        keys = sorted(tabs[j].keys())
        E = len(keys)
        if j == 0:
            out += struct.pack("<ii", 0, E)
        else:
            M = 1
            while M < 2 * E:
                M <<= 1
            idx = np.full(M, -1, np.int32)
            for ei, key in enumerate(keys):
                h = fnv(key) & (M - 1)
                while idx[h] != -1:
                    h = (h + 1) & (M - 1)
                idx[h] = ei
            out += struct.pack("<ii", M, E) + idx.astype("<i4").tobytes() + b"".join(keys)
        ent = bytearray()
        for key in keys:
            t = tabs[j][key]
            ent += t.astype("<u2").tobytes()
            ent += struct.pack("<ii", int(t.sum()), int((t > 0).sum()))
        out += bytes(ent)
    return out


def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]
    d = card["input"]["bytes"]
    Xr, yr = records(sys.argv[2]), records(sys.argv[3])
    X = np.frombuffer(b"".join(Xr), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in yr], dtype=np.int64)
    n = len(X)
    sp = (4 * n) // 5  # tuning split: last 20% in file order
    tabs = build(X[:sp], y[:sp], J, C)
    best, best_acc = 0, -1.0
    for mcode in range(3):
        acc = sum(predict(tabs, X[i], mcode, C) == y[i] for i in range(sp, n))
        if acc > best_acc:
            best, best_acc = mcode, acc
    tabs = build(X, y, J, C)
    open(sys.argv[4], "wb").write(serialize(tabs, best, C))


if __name__ == "__main__":
    main()
```

```c
/* label-ppmc inference: ./infer weights.bin in.rec N
 * PPM-style blended suffix counts; format see train.py. Output: one byte (argmax class, first max wins). */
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

static uint32_t fnv(const unsigned char *k, int j) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < j; i++) { h ^= k[i]; h *= 16777619u; }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, mcode, nlev, C;
    memcpy(&magic, wb, 4); memcpy(&mcode, wb + 4, 4);
    memcpy(&nlev, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != (int32_t)0x50504D31 || mcode < 0 || mcode > 2 ||
        nlev < 1 || nlev > 64 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long esz = 2L * C + 8;
    const unsigned char *p = wb + 16, *end = wb + nw;
    const unsigned char *idxp[64], *blobp[64], *entp[64];
    int32_t Ms[64];
    for (int j = 0; j <= nlev; j++) {
        if (p + 8 > end) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t M, E;
        memcpy(&M, p, 4); memcpy(&E, p + 4, 4); p += 8;
        if (E < 1 || M < 0) { fprintf(stderr, "bad weights size\n"); return 3; }
        idxp[j] = blobp[j] = entp[j] = NULL; Ms[j] = M;
        if (j > 0) {
            if (M < 2 * E) { fprintf(stderr, "bad weights size\n"); return 3; }
            idxp[j] = p; p += 4L * M;
            blobp[j] = p; p += (long)E * j;
        }
        entp[j] = p; p += (long)E * esz;
        if (p > end) { fprintf(stderr, "bad weights size\n"); return 3; }
    }
    if (p != end) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *pv = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k == 0 || k > 255) { fprintf(stderr, "item %ld bad length\n", i); return 3; }
        for (int c = 0; c < C; c++) pv[c] = 1.0 / C;
        for (int j = nlev; j >= 0; j--) {
            if (j > (int)k) continue;
            const unsigned char *ent;
            if (j == 0) ent = entp[0];
            else {
                const unsigned char *key = xi + k - j;
                uint32_t h = fnv(key, j) & ((uint32_t)Ms[j] - 1);
                int32_t ii;
                memcpy(&ii, idxp[j] + 4L * h, 4);
                if (ii < 0) continue;
                while (memcmp(blobp[j] + (long)ii * j, key, j) != 0) {
                    h = (h + 1) & ((uint32_t)Ms[j] - 1);
                    memcpy(&ii, idxp[j] + 4L * h, 4);
                    if (ii < 0) break;
                }
                if (ii < 0) continue;
                ent = entp[j] + (long)ii * esz;
            }
            uint32_t T, D;
            memcpy(&T, ent + 2L * C, 4); memcpy(&D, ent + 2L * C + 4, 4);
            if (!T || !D) continue;
            double e = mcode == 0 ? (double)D / ((double)T + (double)D)
                     : mcode == 1 ? (double)D / (double)T
                                  : (double)D / (2.0 * (double)T);
            for (int c = 0; c < C; c++) {
                uint16_t cnt;
                memcpy(&cnt, ent + 2L * c, 2);
                if (cnt) pv[c] = (1.0 - e) * cnt / (double)T + e * pv[c];
                else pv[c] *= e;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (pv[c] > pv[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```