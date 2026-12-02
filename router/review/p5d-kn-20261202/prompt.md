You are reviewing a reference implementation that will be used as the bar in a pre-registered test. Be concrete and
skeptical. Answer with a numbered list of findings; for each, say BUG, RISK or NOTE, the exact line, and the fix. If the
code is correct, say so and why. Under 500 words.

The code below is an interpolated modified Kneser-Ney character n-gram (Chen & Goodman 1998, TR-10-98 sec. 3.5) for a
next-character task: each item is 16 context bytes and 1 target class (65 classes). train.py writes weights; infer.c
predicts the argmax class. Questions:
1. Are the discounts, continuation counts, gamma and the recursion correct for interpolated modified KN?
2. Does infer.c compute the same distribution as train.py's predict()?
3. Is anything unfair to this model or to a competitor that counts n-grams the same way with additive smoothing?

=== train.py ===
"""Interpolated modified Kneser-Ney character n-gram (reference for queue P5d; Chen & Goodman 1998, TR-10-98, sec. 3.5).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single thread, stdlib + numpy)

For text-like label tasks whose input bytes are the context: each item gives the sequence input + key (17 symbols on
`text`), and every n-gram inside it is counted, as the P5 proposals do. Highest order: raw counts; lower orders:
continuation counts N1+(. h w) (distinct left neighbours inside a sequence). Three discounts per order from count-of-counts
(D1, D2, D3+), each clamped to [0, k]. N-grams at a window's first position have no left neighbour
in the item and add no continuation count; every query's context has one, so only a little data is lost. Order 0 is uniform over the classes. The order N in ORDERS is chosen on the last 20% of train.in in file
order (the card's tuning rule) by accuracy, first best wins; then refitted on all of train.

Weights (little-endian): u32 magic 0x314E4B4C 'LKN1', u32 N, u32 C, u32 n_ctx, u32 n_gram;
n_ctx x (u64 key, f32 gamma), sorted by key; n_gram x (u64 key, f32 a), sorted by key.
key(seq) = len << 56 | seq[0] << 48 | seq[1] << 40 | ... (len <= 7). P(w | h) = a(h w) + gamma(h) P(w | h'),
where h' drops h's oldest symbol; an absent h has a = 0, gamma = 1; P(w | empty below order 1) = 1/C."""
import json, struct, sys

ORDERS = (3, 4, 5, 6, 7)
TUNE = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def key(s):
    k = len(s) << 56
    for i, b in enumerate(s):
        k |= b << (48 - 8 * i)
    return k


def sequences(card, X, Y):
    to_class = [-1] * 256
    for i, ch in enumerate(card["class_chars"]):
        to_class[ord(ch)] = i
    out = []
    for x, y in zip(X, Y):
        s = tuple(to_class[b] for b in x) + (y[0],)
        if min(s) < 0:
            raise SystemExit("input byte outside the classes")
        out.append(s)
    return out


def counts(seqs, top):
    """raw[k][g] = occurrences of k-gram g; cont[k][g] = distinct left neighbours of k-gram g (inside a sequence)."""
    raw = [dict() for _ in range(top + 1)]
    left = [dict() for _ in range(top + 1)]
    for s in seqs:
        L = len(s)
        for i in range(L):
            for k in range(1, top + 1):
                if i + k > L:
                    break
                g = s[i:i + k]
                raw[k][g] = raw[k].get(g, 0) + 1
                if i > 0:
                    left[k].setdefault(g, set()).add(s[i - 1])
    cont = [{g: len(v) for g, v in left[k].items()} for k in range(top + 1)]
    return raw, cont


def discounts(cnt):
    n = [0, 0, 0, 0, 0]
    for c in cnt.values():
        if c <= 4:
            n[c] += 1
    if min(n[1:5]) == 0:
        return (0.5, 1.0, 1.5)   # too few counts to estimate (stated fallback; not reached on `text`)
    y = n[1] / (n[1] + 2 * n[2])
    d = (1 - 2 * y * n[2] / n[1], 2 - 3 * y * n[3] / n[2], 3 - 4 * y * n[4] / n[3])
    # each D_k is clamped to [0, k]: with few types (order 1 on `text`: 65 symbols) the estimate can leave that range,
    # and a negative D3 made gamma(()) negative (independent review, 2026-12-02; dev predictions unchanged)
    return tuple(min(max(v, 0.0), float(k)) for k, v in zip((1, 2, 3), d))


def model(raw, cont, N, C):
    """a[g] and gamma[h] for orders 1..N (h may be empty)."""
    a, gamma = {}, {}
    for k in range(1, N + 1):
        cnt = raw[k] if k == N else cont[k]
        D = discounts(cnt)
        tot, nd = {}, {}
        for g, c in cnt.items():
            h = g[:-1]
            tot[h] = tot.get(h, 0) + c
            nd.setdefault(h, [0, 0, 0])[min(c, 3) - 1] += 1
        for g, c in cnt.items():
            a[g] = max(c - D[min(c, 3) - 1], 0.0) / tot[g[:-1]]
        for h, t in tot.items():
            m = nd[h]
            gamma[h] = (D[0] * m[0] + D[1] * m[1] + D[2] * m[2]) / t
    return a, gamma


def predict(a, gamma, N, C, ctx):
    p = [1.0 / C] * C
    for k in range(1, N + 1):
        h = ctx[len(ctx) - (k - 1):] if k > 1 else ()
        if h not in gamma:
            continue
        g = gamma[h]
        p = [a.get(h + (w,), 0.0) + g * p[w] for w in range(C)]
    best = 0
    for w in range(1, C):
        if p[w] > p[best]:
            best = w
    return best


def main():
    card, X, Y, out = json.load(open(sys.argv[1])), records(sys.argv[2]), records(sys.argv[3]), sys.argv[4]
    C, seqs = card["classes"], sequences(card, X, Y)
    cut = len(seqs) - int(round(TUNE * len(seqs)))
    raw, cont = counts(seqs[:cut], max(ORDERS))
    best = None
    for N in ORDERS:
        a, gamma = model(raw, cont, N, C)
        acc = sum(predict(a, gamma, N, C, s[:-1]) == s[-1] for s in seqs[cut:]) / (len(seqs) - cut)
        print(f"order {N}: tuning accuracy {acc:.4f}", file=sys.stderr)
        if best is None or acc > best[1]:
            best = (N, acc)
    N = best[0]
    raw, cont = counts(seqs, N)
    a, gamma = model(raw, cont, N, C)
    ctx = sorted((key(h), g) for h, g in gamma.items())
    ng = sorted((key(g), v) for g, v in a.items())
    with open(out, "wb") as f:
        f.write(struct.pack("<5I", 0x314E4B4C, N, C, len(ctx), len(ng)))
        for k, g in ctx:
            f.write(struct.pack("<Qf", k, g))
        for k, v in ng:
            f.write(struct.pack("<Qf", k, v))


if __name__ == "__main__":
    main()

=== infer.c ===
/* label-kn inference (see train.py): ./infer weights.bin in.rec N
 * Input record: the context bytes (16 on `text`). Output record: 1 byte, the most probable class (lowest index on a
 * tie). Bytes map to classes by VOCAB, the `text` card's class_chars (transfer/tasks.py's vocabulary); C must match. */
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

static uint32_t u32(const unsigned char *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }

static const char VOCAB[] = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

typedef struct { uint64_t k; float v; } Entry;

static int find(const Entry *e, uint32_t n, uint64_t k, float *v) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) { uint32_t m = (lo + hi) >> 1; if (e[m].k < k) lo = m + 1; else hi = m; }
    if (lo < n && e[lo].k == k) { *v = e[lo].v; return 1; }
    return 0;
}

static uint64_t key(const uint8_t *s, int len) {
    uint64_t k = (uint64_t)len << 56;
    for (int i = 0; i < len; i++) k |= (uint64_t)s[i] << (48 - 8 * i);
    return k;
}

static Entry *table(const unsigned char **p, uint32_t n) {
    Entry *e = malloc((n ? n : 1) * sizeof(Entry));
    for (uint32_t i = 0; i < n; i++) { memcpy(&e[i].k, *p, 8); memcpy(&e[i].v, *p + 8, 4); *p += 12; }
    return e;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    if (nw < 20 || u32(w) != 0x314E4B4C) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t order = u32(w + 4), C = u32(w + 8), nc = u32(w + 12), ng = u32(w + 16);
    if (order < 1 || order > 7 || C != sizeof(VOCAB) - 1 || nw != 20 + 12L * nc + 12L * ng) {
        fprintf(stderr, "weights do not fit\n"); return 3;
    }
    const unsigned char *p = w + 20;
    Entry *ctx = table(&p, nc), *gram = table(&p, ng);
    uint8_t cls[256];
    memset(cls, 255, sizeof cls);
    for (uint32_t i = 0; i < C; i++) cls[(unsigned char)VOCAB[i]] = (uint8_t)i;
    double *prob = malloc(C * sizeof(double));
    uint8_t buf[8];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < order - 1) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        for (uint32_t c = 0; c < C; c++) prob[c] = 1.0 / C;
        for (uint32_t o = 1; o <= order; o++) {
            int hl = (int)o - 1;
            for (int j = 0; j < hl; j++) {
                uint8_t c = cls[xi[k - hl + j]];
                if (c == 255) { fprintf(stderr, "byte outside the classes\n"); return 3; }
                buf[j] = c;
            }
            float g;
            if (!find(ctx, nc, key(buf, hl), &g)) continue;
            for (uint32_t c = 0; c < C; c++) {
                float a = 0.0f;
                buf[hl] = (uint8_t)c;
                find(gram, ng, key(buf, hl + 1), &a);
                prob[c] = (double)a + (double)g * prob[c];
            }
        }
        uint8_t best = 0;
        for (uint32_t c = 1; c < C; c++) if (prob[c] > prob[best]) best = (uint8_t)c;
        fwrite((unsigned char[]){1, 0, 0, 0}, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
