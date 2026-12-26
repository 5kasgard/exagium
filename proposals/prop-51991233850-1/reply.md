```hypothesis
Family: "label-ngstack" — a stacked n-gram Markov ensemble: for each order o=1..6 a Witten-Bell-style
interpolated backoff distribution P_o(c | last o context bytes) is computed from训练 counts, and all six
66-dim distributions are concatenated as features into a multinomial logistic head trained discriminatively
(Adam softmax, L2). Unlike Kneser-Ney (fixed hand-set interpolation) or label-linear (one-hot of raw bytes,
which must rediscover n-gram structure), the head directly learns the optimal per-order mixing weights, which
is exactly what KN fixes by heuristic; on 24k items this should recover KN's signal plus small gains from
learned weighting. Costs stay tiny: 6 binary searches + a 396x66 dot product per item, far below KN's cost.
Count tables are stored sparsely (sorted keys) so weights stay ~3 MB. Failure mode: if the discriminative
head cannot beat KN's tuned interpolation, dev accuracy will land at or below 0.5157 — that result would
show the stacking adds nothing over classical smoothing and the family should be rejected.
```

```python
"""label-ngstack: stacked backoff n-gram distributions + discriminative softmax head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features: for orders o=1..6, Witten-Bell-style interpolated backoff P_o(c|last o ctx bytes),
ALPHA fixed (no tuning split used). Head: float32 W[6*66][65], b2[65], Adam lr 3e-3, L2 1e-4,
minibatch 64, epochs min(100, ceil(600000/n)).
weights.bin: int32 magic 0x4E473231, V=66, O=6, C=65, F=396; float32 ALPHA; int32 uni[66];
int8 bmap[256] (byte -> symbol, 65=unknown) + pad to 8; then per order o: int32 no, int32 pad,
int64 keys[no] (sorted), int32 offs[no+1], pad to 8, int32 cls[np], int32 cnt[np] (np=offs[no])."""
import json, math, struct, sys
import numpy as np

V, UNK, ORDERS, ALPHA, MAGIC = 66, 65, 6, 0.4, 0x4E473231
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    bmap = np.full(256, UNK, np.int64)
    for i, ch in enumerate(card["class_chars"]):
        bmap[ord(ch)] = i
    S = bmap[X]  # n x d symbols
    assert S.min() >= 0 and S.max() < V

    # counts: per order o (1..6), dict ctx-key -> dict class -> count
    co = [dict() for _ in range(ORDERS)]
    for i in range(n):
        sy = S[i]
        yy = int(y[i])
        for o in range(1, ORDERS + 1):
            key = 0
            for t in range(d - o, d):
                key = key * V + int(sy[t])
            dd = co[o - 1].setdefault(key, {})
            dd[yy] = dd.get(yy, 0) + 1

    uni = np.bincount(y, minlength=V).astype(np.int64)

    # features
    F = ORDERS * V
    Z = np.empty((n, F), np.float32)
    for i in range(n):
        sy = S[i]
        P = np.full(V, 1.0 / V)
        for o in range(1, ORDERS + 1):
            key = 0
            for t in range(d - o, d):
                key = key * V + int(sy[t])
            dd = co[o - 1].get(key)
            if dd:
                cnt = np.zeros(V)
                for c2, v in dd.items():
                    cnt[c2] = v
                tot = cnt.sum()
                P = (cnt + ALPHA * P) / (tot + ALPHA)
            Z[i, (o - 1) * V:o * V] = P

    # softmax head
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(Sx):
                Sx = Sx - Sx.max(axis=1, keepdims=True)
                Pm = np.exp(Sx)
                Pm /= Pm.sum(axis=1, keepdims=True)
                Pm[np.arange(len(yy)), yy] -= 1.0
                return (Pm / len(yy)).astype(np.float32)

            g = sg(z @ W + b2)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i2, (p, gr) in enumerate(zip(params, grads)):
                m, v2 = state[i2]
                m *= 0.9
                m += 0.1 * gr
                v2 *= 0.999
                v2 += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v2 / (1 - 0.999 ** t)) + 1e-8)

    # serialize
    buf = bytearray()
    buf += struct.pack("<5i", MAGIC, V, ORDERS, C, F)
    buf += struct.pack("<f", ALPHA)
    buf += uni.astype("<i4").tobytes()
    buf += bmap.astype(np.int8).tobytes()
    while len(buf) % 8:
        buf += b"\0"
    for o in range(ORDERS):
        keys = sorted(co[o].keys())
        offs = [0]
        cls, cnts = [], []
        for k in keys:
            dd = co[o][k]
            for c2 in sorted(dd):
                cls.append(c2)
                cnts.append(dd[c2])
            offs.append(len(cls))
        buf += struct.pack("<2i", len(keys), 0)
        buf += np.asarray(keys, "<i8").tobytes()
        buf += np.asarray(offs, "<i4").tobytes()
        while len(buf) % 8:
            buf += b"\0"
        buf += np.asarray(cls, "<i4").tobytes()
        buf += np.asarray(cnts, "<i4").tobytes()
    open(sys.argv[4], "wb").write(bytes(buf))


if __name__ == "__main__":
    main()
```

```c
/* label-ngstack inference: ./infer weights.bin in.rec N
 * Recomputes per-order backoff distributions from stored sparse counts, applies the
 * trained softmax head, emits one class byte per record. Validates the weights size. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define V 66
#define UNK 65
#define O 6
#define CS 65
#define F (O * V)
#define MAGIC 0x4E473231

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

static int32_t i32(const unsigned char *p) { int32_t v; memcpy(&v, p, 4); return v; }
static int64_t i64(const unsigned char *p) { int64_t v; memcpy(&v, p, 8); return v; }
static float f32(const unsigned char *p) { float v; memcpy(&v, p, 4); return v; }

/* find key in sorted int64 array of length no; return index or -1 */
static long bsearch64(const unsigned char *keys, long no, uint64_t key) {
    long lo = 0, hi = no - 1;
    while (lo <= hi) {
        long mid = lo + (hi - lo) / 2;
        uint64_t k = (uint64_t)i64(keys + mid * 8);
        if (k == key) return mid;
        if (k < key) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 + 4 + 4 * V + 256) { fprintf(stderr, "bad weights\n"); return 3; }
    if (i32(wb) != MAGIC || i32(wb + 4) != V || i32(wb + 8) != O || i32(wb + 12) != CS
        || i32(wb + 16) != F) { fprintf(stderr, "bad weights header\n"); return 3; }
    float alpha = f32(wb + 20);
    if (!(alpha > 0.0f)) { fprintf(stderr, "bad alpha\n"); return 3; }
    const unsigned char *uni = wb + 24;
    const unsigned char *bmap = uni + 4 * V;
    const unsigned char *base = bmap + 256;
    while ((base - wb) % 8) base++;

    /* pass 1: compute expected size */
    {
        const unsigned char *p = base;
        for (int o = 0; o < O; o++) {
            if (p + 8 > wb + nw) { fprintf(stderr, "bad weights size\n"); return 3; }
            long no = i32(p);
            if (no < 0) { fprintf(stderr, "bad weights size\n"); return 3; }
            const unsigned char *offp = p + 8 + no * 8;
            if (offp + 4L * (no + 1) > wb + nw) { fprintf(stderr, "bad weights size\n"); return 3; }
            long np = i32(offp + 4L * no);
            if (np < 0) { fprintf(stderr, "bad weights size\n"); return 3; }
            p = offp + 4L * (no + 1);
            while ((p - wb) % 8) p++;
            p += 8L * np;
        }
        if (p != wb + nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    }

    /* per-order block pointers */
    const unsigned char *keysP[O], *offsP[O], *clsP[O], *cntP[O];
    long nos[O];
    {
        const unsigned char *p = base;
        for (int o = 0; o < O; o++) {
            long no = i32(p); nos[o] = no;
            keysP[o] = p + 8;
            offsP[o] = keysP[o] + 8L * no;
            p = offsP[o] + 4L * (no + 1);
            while ((p - wb) % 8) p++;
            long np = i32(offsP[o] + 4L * no);
            clsP[o] = p; cntP[o] = p + 4L * np;
            p = cntP[o] + 4L * np;
        }
        /* head follows last block */
    }
    const unsigned char *head = NULL;
    {
        const unsigned char *p = base;
        for (int o = 0; o < O; o++) {
            long np = i32(offsP[o] + 4L * nos[o]);
            p = cntP[o] + 4L * np;
        }
        head = p;
        if (head + 4L * F * CS + 4L * CS > wb + nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    }
    const float *Wm = (const float *)head;      /* F x C, row-major */
    const float *b2 = (const float *)(head + 4L * F * CS);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double P[V], Q[V];
    float feat[F], sc[CS];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        int sy[16];
        for (int t = 0; t < 16; t++) sy[t] = bmap[xi[t]];
        for (int c = 0; c < V; c++) P[c] = 1.0 / (double)V;
        for (int o = 1; o <= O; o++) {
            uint64_t key = 0;
            for (int t = 16 - o; t < 16; t++) key = key * (uint64_t)V + (uint64_t)sy[t];
            long idx = bsearch64(keysP[o - 1], nos[o - 1], key);
            if (idx >= 0) {
                long a = i32(offsP[o - 1] + 4L * idx);
                long b = i32(offsP[o - 1] + 4L * (idx + 1));
                double tot = 0.0;
                for (int c = 0; c < V; c++) Q[c] = 0.0;
                for (long j = a; j < b; j++) {
                    int cls = i32(clsP[o - 1] + 4L * j);
                    int cnt = i32(cntP[o - 1] + 4L * j);
                    if (cls >= 0 && cls < V) { Q[cls] = (double)cnt; tot += (double)cnt; }
                }
                for (int c = 0; c < V; c++) P[c] = (Q[c] + (double)alpha * P[c]) / (tot + (double)alpha);
            }
            for (int c = 0; c < V; c++) feat[(o - 1) * V + c] = (float)P[c];
        }
        for (int c = 0; c < CS; c++) {
            float s = b2[c];
            for (int j = 0; j < F; j++) s += feat[j] * Wm[(long)j * CS + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < CS; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```