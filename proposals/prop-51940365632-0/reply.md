```hypothesis
Family: PPM-C character prediction with exclusion (Prediction by Partial Matching, Cleary & Witten 1984 / Teahan) exported as a flat trie LUT — distinct from interpolated Kneser-Ney (different escape-based recursion, no discount parameters).
Why it should do well here: each dev item is a 16-byte suffix context of the same generative stream the training pairs come from, so exact-match contexts of length up to 16 are extremely predictive; PPM's escape recursion degrades gracefully to shorter suffixes and its exclusion step recovers probability mass that KN's fixed discounts leave behind. Inference is one trie walk plus one pass over <=65 classes per level: ~10-30k instructions/item, far below label-gbdt and well under label-kn's cost if comparable.
Plan: train.py builds a byte-suffix trie of orders 1..16 from (context,label) pairs and serializes counts; infer.c walks the deepest available suffix and computes PPM-C probabilities with exclusion for all 65 classes.
Failure mode: if dev accuracy lands well below 0.50 (clearly under label-kn's 0.5157) rather than matching/beating it at lower ns/item, the escape-based blending is a worse fit for this data and the family should be dropped.
```

```python
"""PPM-C trie family for fixed-size byte label tasks (Cleary & Witten 1984, with exclusion).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: dict/sorted order, no RNG)
Builds a byte-suffix trie of orders 1..input_bytes over (context -> label) pairs, then serializes:
int32 magic 0x31504D50, num_nodes, num_entries; per node: int32 base; per child entry: int32 byte, count, child id.
Node 0 is the root (order-0 unigram counts). infer.c does PPM-C with escape t/(n+t) and exclusion."""
import json, struct, sys

import numpy as np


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
    n = X.shape[0]
    root = {}
    for i in range(n):
        for k in range(1, d + 1):
            cur = root
            for j in range(d - k, d):
                b = int(X[i, j])
                e = cur.get(b)
                if e is None:
                    e = [0, {}]
                    cur[b] = e
                cur = e[1]
            b = int(y[i])
            e = cur.get(b)
            if e is None:
                e = [0, {}]
                cur[b] = e
            e[0] += 1

    nodes = []

    def visit(node):
        my = len(nodes)
        nodes.append(None)
        ents = []
        for b in sorted(node):
            cnt, ch = node[b]
            ents.append((b, cnt, visit(ch)))
        nodes[my] = ents
        return my

    visit(root)
    entries = []
    bases = []
    for ents in nodes:
        bases.append(len(entries))
        entries.extend(ents)
    out = struct.pack("<3i", 0x31504D50, len(nodes), len(entries))
    out += struct.pack("<%di" % len(nodes), *bases)
    for b, c, cid in entries:
        out += struct.pack("<3i", b, c, cid)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* PPM-C trie inference: ./infer weights.bin in.rec N
 * Weight format (see train.py): int32 magic 0x31504D50, num_nodes, num_entries;
 * int32 base[num_nodes]; then num_entries x (int32 byte, int32 count, int32 child).
 * For each record (context of k bytes) walk suffix contexts of length min(k,16)..0 and
 * compute PPM-C probabilities with escape t/(n+t) and exclusion; output argmax class (first max). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_ORDER 16
#define MAGIC 0x31504D50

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
    if (nw < 12 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nn = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t ne = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (nn < 1 || ne < 0 || nn > 100000000 || ne > 400000000 ||
        nw != 12L + 4L * nn + 12L * (long)ne) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    int32_t *w = (int32_t *)(wb + 12);        /* requires 4-byte alignment: file size multiple of 4 */
    int32_t *base = w;                        /* [nn] */
    int32_t *cb = base + nn;                  /* child byte  [ne] */
    int32_t *cc = cb + ne;                    /* child count [ne] */
    int32_t *cid = cc + ne;                   /* child node  [ne] */
    long long *tot = malloc(sizeof(long long) * nn);
    long long *tst = malloc(sizeof(long long) * nn);
    for (int32_t u = 0; u < nn; u++) {
        long long n = 0, t = 0;
        int32_t b0 = base[u], b1 = (u + 1 < nn) ? base[u + 1] : ne;
        for (int32_t e = b0; e < b1; e++) {
            if (e < 0 || e >= ne) { fprintf(stderr, "bad weights\n"); return 3; }
            if (cc[e] > 0) { n += cc[e]; t++; }
        }
        tot[u] = n; tst[u] = t;
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int node[MAX_ORDER + 1];
    double prob[256];
    unsigned char dec[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int K = k < MAX_ORDER ? (int)k : MAX_ORDER;
        node[0] = 0;
        for (int j = 1; j <= K; j++) {
            node[j] = -1;
            if (node[j - 1] < 0) continue;
            int32_t b0 = base[node[j - 1]], b1 = (node[j - 1] + 1 < nn) ? base[node[j - 1] + 1] : ne;
            unsigned char want = xi[k - j];
            for (int32_t e = b0; e < b1; e++)
                if (cb[e] == (int32_t)want) { node[j] = cid[e]; break; }
        }
        for (int c = 0; c < 256; c++) { prob[c] = 1.0; dec[c] = 0; }
        for (int j = K; j >= 0; j--) {
            int u = node[j];
            if (u < 0) continue;
            long long n = tot[u], t = tst[u];
            if (n <= 0) continue;
            double esc = (double)t / (double)(n + t);
            int32_t b0 = base[u], b1 = (u + 1 < nn) ? base[u + 1] : ne;
            for (int32_t e = b0; e < b1; e++) {
                int c = cb[e];
                if (cc[e] > 0 && !dec[c]) {
                    prob[c] *= (double)cc[e] / (double)(n + t);
                    dec[c] = 1;
                }
            }
            for (int c = 0; c < 256; c++) if (!dec[c]) prob[c] *= esc;
        }
        for (int c = 0; c < 256; c++) if (!dec[c]) prob[c] *= 1e-12;
        int best = 0;
        for (int c = 1; c < 256; c++) if (prob[c] > prob[best]) best = c;
        unsigned char ob = (unsigned char)best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```