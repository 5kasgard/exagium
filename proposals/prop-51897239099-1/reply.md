```hypothesis
Family: label-ppm — a Prediction-by-Partial-Matching character model (PPMC variant: multiplicative
escapes plus longer-context exclusion), distinct from interpolated/backoff Kneser-Ney. Training builds,
for each context length L=1..16, a table of hashed 64-bit context codes -> (next-symbol, count) pairs
plus a unigram table; no hidden weights, no RNG, exactly reproducible.
Why it should do well: 16 bytes of context is long, so most mass should come from the longest seen
suffix, and PPM's escape + exclusion renormalisation is known to be competitive with (often better than)
modified KN on small character corpora, while inference is ~16 binary searches per item — far cheaper
than KN-LUT's flat table lookups (target: >=0.5157 dev accuracy or ~=it at a few hundred Ir/item).
What would show it does not: dev accuracy clearly below 0.5157 (e.g. <0.49, outside one stderr), or
matching accuracy only at higher per-item cost than label-kn.
```

```python
"""label-ppm: PPM character model (PPMC escapes + exclusion) for next-char from 16 raw bytes.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Per context length L=1..d we hash each record's last L context bytes into a uint64 rolling code and
count (code, next-class) pairs. weights.bin: int32 magic 0x50504D31, d, maxOrder, C; 256-byte byte->symbol
map (unseen bytes -> C); int32 unigram[C]; then for L=1..d: int32 nCodes; uint64 codes[nCodes] (sorted);
int32 offs[nCodes+1] into pair arrays; uint8 nexts[M]; uint32 counts[M] (pairs sorted by code then next)."""
import json, struct, sys

import numpy as np

MAGIC = 0x50504D31
BASE = 131


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    bmap = np.full(256, C, np.uint8)
    for i, ch in enumerate(card["class_chars"]):
        bmap[ord(ch)] = i
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], np.int64)
    X = bmap[Xb].astype(np.uint64)
    n = len(y)
    uni = np.bincount(y, minlength=C).astype(np.int32)
    out = (struct.pack("<4i", MAGIC, d, d, C) + bmap.tobytes()
           + uni.astype("<i4").tobytes())
    codes = np.zeros(n, np.uint64)
    Bv = np.uint64(BASE)
    for L in range(1, d + 1):
        codes = codes * Bv + X[:, d - 1]
        idx = np.lexsort((y, codes))
        c, t = codes[idx], y[idx]
        newc = np.empty(n, bool)
        newc[0] = True
        newc[1:] = c[1:] != c[:-1]
        newp = newc.copy()
        newp[1:] |= t[1:] != t[:-1]
        starts = np.flatnonzero(newp)
        uniq = c[newc]
        pair_off = np.searchsorted(starts, np.flatnonzero(newc)).astype(np.int32)
        nexts = t[starts].astype(np.uint8)
        rlen = np.diff(np.append(starts, n)).astype(np.uint32)
        offs = np.append(pair_off, np.int32(len(starts))).astype(np.int32)
        out += (struct.pack("<i", len(uniq)) + uniq.astype("<u8").tobytes()
                + offs.astype("<i4").tobytes() + nexts.tobytes()
                + rlen.astype("<u4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ppm inference: ./infer weights.bin in.rec N
 * PPM (PPMC) with exclusion. Per item: map bytes to symbols, rolling-hash every suffix context,
 * then for L=16..1 look up the context table: children not matched at longer levels get count/(T'+E'),
 * all still-escaping symbols get E'/(T'+E'); finally a unigram + uniform fallback. Output: 1 byte argmax. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

typedef struct {
    const uint64_t *codes; const int32_t *offs;
    const uint8_t *nexts; const uint32_t *cnts; int32_t n;
} Level;

static int find_code(const Level *lv, uint64_t key) {
    int lo = 0, hi = lv->n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (lv->codes[mid] == key) return mid;
        if (lv->codes[mid] < key) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, d, mo, C;
    memcpy(&mg, w, 4); memcpy(&d, w + 4, 4); memcpy(&mo, w + 8, 4); memcpy(&C, w + 12, 4);
    if (mg != 0x50504D31 || d < 1 || d > 64 || C < 1 || C > 255) { fprintf(stderr, "bad weights\n"); return 3; }
    long rem = nw - 16;
    const unsigned char *cur = w + 16;
#define NEED(k) if (rem < (k)) { fprintf(stderr, "bad weights size\n"); return 3; } rem -= (k);
    NEED(256)
    const unsigned char *bmap = cur; cur += 256;
    NEED(4L * C)
    const int32_t *uni = (const int32_t *)cur; cur += 4L * C;
    Level lv[64];
    for (int L = 1; L <= d; L++) {
        NEED(4)
        int32_t n; memcpy(&n, cur, 4); cur += 4;
        if (n < 0) { fprintf(stderr, "bad weights size\n"); return 3; }
        NEED(8L * n + 4L * ((long)n + 1))
        lv[L - 1].codes = (const uint64_t *)cur; cur += 8L * n;
        lv[L - 1].offs = (const int32_t *)cur; cur += 4L * ((long)n + 1);
        long M = n ? lv[L - 1].offs[n] : 0;
        if (M < 0) { fprintf(stderr, "bad weights size\n"); return 3; }
        NEED(5L * M)
        lv[L - 1].nexts = cur; cur += M;
        lv[L - 1].cnts = (const uint32_t *)cur; cur += 4L * M;
        lv[L - 1].n = n;
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *prob = malloc(sizeof(double) * C);
    unsigned char done[256], sym[64];
    uint64_t code[65];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) sym[j] = bmap[x[pos + 4 + j]];
        pos += 4 + k;
        code[0] = 0;
        for (int L = 1; L <= d; L++) code[L] = code[L - 1] * 131ULL + sym[d - 1];
        memset(done, 0, 256);
        done[C] = 1; /* "other" symbol never predicted */
        for (int s = 0; s < C; s++) prob[s] = 1.0;
        for (int L = d; L >= 1; L--) {
            int kk = find_code(&lv[L - 1], code[L]);
            if (kk < 0) continue;
            long o = lv[L - 1].offs[kk], o1 = lv[L - 1].offs[kk + 1];
            double T = 0.0; long E = 0;
            for (long p2 = o; p2 < o1; p2++) {
                int s = lv[L - 1].nexts[p2];
                if (!done[s]) { T += (double)lv[L - 1].cnts[p2]; E++; }
            }
            double denom = T + (double)E;
            double esc = denom > 0.0 ? (double)E / denom : 0.0;
            for (long p2 = o; p2 < o1; p2++) {
                int s = lv[L - 1].nexts[p2];
                if (!done[s]) { prob[s] *= (double)lv[L - 1].cnts[p2] / denom; done[s] = 1; }
            }
            if (esc < 1.0)
                for (int s = 0; s < C; s++) if (!done[s]) prob[s] *= esc;
        }
        double T = 0.0; long E = 0, Z = 0;
        for (int s = 0; s < C; s++) if (!done[s]) {
            Z++;
            if (uni[s] > 0) { T += (double)uni[s]; E++; }
        }
        double denom = T + (double)E;
        for (int s = 0; s < C; s++) if (!done[s]) {
            if (denom > 0.0) prob[s] *= ((double)uni[s] + (double)E / (double)Z) / denom;
            else prob[s] *= 1.0 / (double)C;
        }
        unsigned char best = 0;
        for (int s = 1; s < C; s++) if (prob[s] > prob[best]) best = (unsigned char)s;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```