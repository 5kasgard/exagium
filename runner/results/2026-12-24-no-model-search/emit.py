"""Builds the feature library, and turns a program that search.py found into a Forge candidate (train.py and SSE2 infer.c).
    python3 emit.py library BUILT_TASK_DIR        # writes lib.json and train_features.npz for search.py (training data only)
    python3 emit.py candidate ISLAND.json CELL DIR   # writes DIR/train.py and DIR/infer.c for the program in that archive cell
Needs numpy. The search itself: gcc -O3 -march=native -shared -fPIC -o gb.so gb.c -lm; python3 search.py SEED 4000 islandSEED.json"""
import json, os, struct, sys

import numpy as np

KS = {'x': [0], 'D': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22, 24], 'C': [1, 2, 3, 4, 5, 6, 7, 8, 10, 12], 'M': [1, 2, 3, 4, 5, 6, 8], 'U': [1, 2, 4, 8, 16], 'W': [1, 2, 4, 8, 16]}
SEGS = {'all': None, 'h1': 'h1', 'h2': 'h2', 'b0': 0, 'b1': 1, 'b2': 2, 'b3': 3}


def recs(p):
    b=open(p,"rb").read(); i=0; out=[]
    while i<len(b):
        n=struct.unpack_from("<I",b,i)[0]; out.append(b[i+4:i+4+n]); i+=4+n
    return out


def offs(n):   # 16-byte blocks that cover n positions; the last one overlaps
    o=list(range(0,n-15,16)); 
    if n%16: o.append(n-16)
    return o


def seq(X,ty,k):
    a=X.astype(np.int16)
    if ty=="x": return a
    if ty=="D": return np.abs(a[:,k:]-a[:,:-k])
    if ty=="C": return np.abs(((a[:,:-2*k]+a[:,2*k:]+1)>>1)-a[:,k:-k])
    if ty=="M": d=np.abs(a[:,k:]-a[:,:-k]); return np.minimum(d[:,:-k],d[:,k:])
    if ty=="U": return np.maximum(a[:,k:]-a[:,:-k],0)
    if ty=="W": return np.maximum(a[:,:-k]-a[:,k:],0)


def blocks(ty,k): return offs(64-{"x":0,"D":k,"C":2*k,"M":2*k,"U":k,"W":k}[ty])


def pick(n,seg):
    if seg=="all": return list(range(n))
    if seg=="h1": return list(range((n+1)//2))
    if seg=="h2": return list(range(n//2,n))
    return [int(seg[1])] if int(seg[1])<n else None


def feature(X,f,cache={}):
    ty,k,red,bl=f; s=seq(X,ty,k); o=blocks(ty,k); idx=np.concatenate([np.arange(o[b],o[b]+16) for b in bl]); v=s[:,idx]
    return (v.max(1) if red=="max" else v.min(1) if red=="min" else v.sum(1)).astype(np.int32)


def library():
    out = []
    for ty, ks in KS.items():
        for k in ks:
            n = len(blocks(ty, k))
            for red in (("max", "sum", "min") if ty == "x" else ("max", "sum")):
                done = set()
                for seg in SEGS:
                    bl = pick(n, seg)
                    if bl is None or tuple(bl) in done:
                        continue
                    done.add(tuple(bl)); out.append((ty, k, red, tuple(bl)))
    return out


LIB = library()
TRAIN = r'''"""Found by a search that calls no language model (MAP-Elites over byte-sequence features and boosted oblivious trees).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib + numpy)
Features: (sequence, lag k, reduction, 16-byte blocks). Trees: logistic boosting, one split per level. infer.c computes the same features."""
import struct, sys

import numpy as np

FEATS = @FEATS@
D, T, LR, LAM, NB = @D@, @T@, @LR@, @LAM@, 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k]); i += 4 + k
    return out


def feature(X, ty, k, red, bl):
    a = X.astype(np.int16)
    s = {"x": lambda: a, "D": lambda: np.abs(a[:, k:] - a[:, :-k]), "C": lambda: np.abs(((a[:, :-2 * k] + a[:, 2 * k:] + 1) >> 1) - a[:, k:-k]),
         "M": lambda: (lambda d: np.minimum(d[:, :-k], d[:, k:]))(np.abs(a[:, k:] - a[:, :-k])),
         "U": lambda: np.maximum(a[:, k:] - a[:, :-k], 0), "W": lambda: np.maximum(a[:, :-k] - a[:, k:], 0)}[ty]()
    n = s.shape[1]; o = list(range(0, n - 15, 16)) + ([n - 16] if n % 16 else [])
    v = s[:, np.concatenate([np.arange(o[b], o[b] + 16) for b in bl])]
    return (v.max(1) if red == "max" else v.min(1) if red == "min" else v.sum(1)).astype(np.int32)


def main():
    X = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, 64)
    y = np.frombuffer(b"".join(records(sys.argv[3])), np.uint8).astype(np.float64)
    F = [feature(X, *f) for f in FEATS]
    edges = [np.unique(np.quantile(v, np.linspace(0, 1, 65)[1:-1], method="lower")) for v in F]
    B = [np.searchsorted(e, v, side="left") for e, v in zip(edges, F)]
    s = np.full(len(y), np.log(y.sum() / (len(y) - y.sum()))); bias = s[0]
    fi, th, lf = [], [], []
    for _ in range(T):
        p = 1 / (1 + np.exp(-s)); g, h, L = p - y, p * (1 - p), np.zeros(len(y), np.int64)
        for d in range(D):
            best = (-1.0, 0, 0)
            for j, b in enumerate(B):
                nl = 1 << d; i = L * NB + b
                G = np.bincount(i, g, nl * NB).reshape(nl, NB); H = np.bincount(i, h, nl * NB).reshape(nl, NB)
                lg, lh = np.cumsum(G, 1)[:, :-1], np.cumsum(H, 1)[:, :-1]; rg, rh = G.sum(1)[:, None] - lg, H.sum(1)[:, None] - lh
                q = (lg * lg / (lh + LAM) + rg * rg / (rh + LAM)).sum(0); c = int(q.argmax())
                if q[c] > best[0] + 1e-9: best = (q[c], j, c)
            _, j, c = best; L |= (B[j] > c).astype(np.int64) << d
            fi.append(j); th.append(int(edges[j][c]) if c < len(edges[j]) else 65535)
        w = -LR * np.bincount(L, g, 1 << D) / (np.bincount(L, h, 1 << D) + LAM)
        lf += [int(round(x * 2048)) for x in w]; s = s + w[L]
    open(sys.argv[4], "wb").write(struct.pack("<4i", 0x31454D4E, D, T, int(round(bias * 2048))) + struct.pack(f"<{len(fi)}B", *fi) + bytes(-len(fi) % 4)
                                  + struct.pack(f"<{len(th)}H", *th) + struct.pack(f"<{len(lf)}h", *lf))


if __name__ == "__main__":
    main()
'''
HEAD = r'''/* Found by a search that calls no language model: SSE2 byte features, then boosted oblivious trees read from weights.bin.
 * ./infer weights.bin in.rec N : each input record is 64 bytes, each output record is one byte (1 = anomaly). */
#include <emmintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define D @D@
#define T @T@
#define LD(o) _mm_loadu_si128((const __m128i *)(r + (o)))
#define ABSD(a, b) _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a))
#define MX _mm_max_epu8
#define SAD(v) _mm_sad_epu8(v, _mm_setzero_si128())

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

/* eight maxima at once: interleave and take the larger half, three times, then fold */
static inline void max8(uint16_t *f, __m128i a, __m128i b, __m128i c, __m128i d, __m128i e, __m128i g, __m128i h, __m128i i) {
    a = MX(_mm_unpacklo_epi8(a, b), _mm_unpackhi_epi8(a, b)); c = MX(_mm_unpacklo_epi8(c, d), _mm_unpackhi_epi8(c, d));
    e = MX(_mm_unpacklo_epi8(e, g), _mm_unpackhi_epi8(e, g)); h = MX(_mm_unpacklo_epi8(h, i), _mm_unpackhi_epi8(h, i));
    a = MX(_mm_unpacklo_epi16(a, c), _mm_unpackhi_epi16(a, c)); e = MX(_mm_unpacklo_epi16(e, h), _mm_unpackhi_epi16(e, h));
    a = MX(_mm_unpacklo_epi32(a, e), _mm_unpackhi_epi32(a, e)); a = MX(a, _mm_srli_si128(a, 8));
    _mm_storeu_si128((__m128i *)f, _mm_unpacklo_epi8(a, _mm_setzero_si128()));
}

/* four sums at once from their psadbw halves */
static inline __m128i sum4(__m128i a, __m128i b, __m128i c, __m128i d) {
    return _mm_madd_epi16(_mm_packs_epi32(_mm_packs_epi32(a, b), _mm_packs_epi32(c, d)), _mm_set1_epi16(1));
}

static inline void features(const unsigned char *r, uint16_t *f) {
    const __m128i z = _mm_setzero_si128(); (void)z;
@BODY@}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    const unsigned char *w = slurp(argv[1], &nw);
    const long nf = (long)D * T, o1 = 16 + ((nf + 3) & ~3L), o2 = o1 + 2 * nf;
    int32_t hd[4];
    if (nw != o2 + 2L * T * (1 << D)) { fprintf(stderr, "bad weights size\n"); return 3; }
    memcpy(hd, w, 16);
    if (hd[0] != 0x31454D4E || hd[1] != D || hd[2] != T) { fprintf(stderr, "bad weights\n"); return 3; }
    for (long i = 0; i < nf; i++) if (w[16 + i] >= @NF@) { fprintf(stderr, "bad feature\n"); return 3; }
    const unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char *out = malloc(N ? 5 * N : 1);
    if (N > (nx / 68)) { fprintf(stderr, "truncated input\n"); return 3; }
    uint16_t f[@NFP@];
    for (long i = 0; i < N; i++, pos += 68) {
        uint32_t k; memcpy(&k, x + pos, 4);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(x + pos + 4, f);
        const unsigned char *a = w + 16; const uint16_t *th = (const uint16_t *)(w + o1); const int16_t *lf = (const int16_t *)(w + o2);
        int32_t s = hd[3];
        for (int t = 0; t < T; t++, a += D, th += D, lf += 1 << D) s += lf[@IDX@];
        const uint32_t one = 1; memcpy(out + 5 * i, &one, 4); out[5 * i + 4] = s > 0;
    }
    if (N) fwrite(out, 1, 5 * N, stdout);
    return 0;
}
'''


def cgen(feats,Dp,Tn):
    L=[];have={}
    def blk(ty,k,b):
        key=(ty,k,b)
        if key in have: return have[key]
        o=blocks(ty,k)[b]; v=f"{ty.lower()}{k}_{b}"
        e={"x":f"LD({o})","D":f"ABSD(LD({o}), LD({o+k}))","C":f"ABSD(_mm_avg_epu8(LD({o}), LD({o+2*k})), LD({o+k}))",
           "M":f"_mm_min_epu8(ABSD(LD({o}), LD({o+k})), ABSD(LD({o+k}), LD({o+2*k})))","U":f"_mm_subs_epu8(LD({o+k}), LD({o}))","W":f"_mm_subs_epu8(LD({o}), LD({o+k}))"}[ty]
        L.append(f"    const __m128i {v} = {e};"); have[key]=v; return v
    order=sorted(range(len(feats)),key=lambda i:(feats[i][2]=="sum",i)); mx=[i for i in order if feats[i][2]!="sum"]; sm=[i for i in order if feats[i][2]=="sum"]
    def red(i):
        ty,k,rd,bl=feats[i]; vs=[blk(ty,k,b) for b in bl]
        if rd=="min": vs=[f"_mm_xor_si128({v}, _mm_set1_epi8(-1))" for v in vs]
        if rd=="sum": vs=[f"SAD({v})" for v in vs]
        e=vs[0]
        for v in vs[1:]: e=f"{'_mm_add_epi32' if rd=='sum' else 'MX'}({e}, {v})"
        return e
    slot={}; at=0
    for g in range(0,len(mx),8):
        grp=mx[g:g+8]; args=[red(i) for i in grp]+["z"]*(8-len(grp)); L.append(f"    max8(f + {at}, "+", ".join(args)+");")
        for j,i in enumerate(grp):
            slot[i]=at+j
            if feats[i][2]=="min": L.append(f"    f[{at+j}] = 255 - f[{at+j}];")
        at+=8
    for g in range(0,len(sm),8):
        grp=sm[g:g+8]; args=[red(i) for i in grp]+["z"]*(8-len(grp))
        L.append(f"    _mm_storeu_si128((__m128i *)(f + {at}), _mm_packs_epi32(sum4({', '.join(args[:4])}), "+(f"sum4({', '.join(args[4:])})" if len(grp)>4 else "z")+"));")
        for j,i in enumerate(grp): slot[i]=at+j
        at+=8
    idx=" | ".join(f"(f[a[{d}]] > th[{d}]) << {d}" if d else "(f[a[0]] > th[0])" for d in range(Dp))
    perm=sorted(range(len(feats)),key=lambda i:slot[i])   # features are numbered by their place in f
    # places left empty by a group of fewer than eight are never named by a tree: number features by slot
    c=HEAD
    for a,b in (("@BODY@","\n".join(L)+"\n"),("@D@",str(Dp)),("@T@",str(Tn)),("@NFP@",str(at)),("@NF@",str(at)),("@IDX@",idx)): c=c.replace(a,b)
    return c,slot


def make(g,Tn,dst):
    feats=[tuple(LIB[j][:3])+(tuple(LIB[j][3]),) for j in g["f"]]
    c,slot=cgen(feats,g["D"],Tn)
    t=TRAIN
    for a,b in (("@FEATS@","["+",\n         ".join(repr(f) for f in feats)+"]"),("@D@",str(g["D"])),("@T@",str(Tn)),("@LR@",str(g["lr"])),("@LAM@",str(g["lam"]))): t=t.replace(a,b)
    t=t.replace("struct.pack(f\"<{len(fi)}B\", *fi)","struct.pack(f\"<{len(fi)}B\", *[SLOT[j] for j in fi])").replace("NB = ","NB = ",1).replace("\n\n\ndef records","\nSLOT = "+repr([slot[i] for i in range(len(feats))])+"   # where infer.c keeps each feature\n\n\ndef records",1)
    os.makedirs(dst,exist_ok=True); open(dst+"/train.py","w").write(t); open(dst+"/infer.c","w").write(c)


if __name__ == "__main__":
    if sys.argv[1] == "library":
        X = np.frombuffer(b"".join(recs(sys.argv[2] + "/train.in")), np.uint8).reshape(-1, 64)
        y = np.frombuffer(b"".join(recs(sys.argv[2] + "/train.key")), np.uint8)
        np.savez("train_features.npz", FX=np.stack([feature(X, f) for f in LIB]), y=y); json.dump([list(f) for f in LIB], open("lib.json", "w"))
    else:
        cell, _, g, T, *_ = next(a for a in json.load(open(sys.argv[2]))["archive"] if a[0] == int(sys.argv[3]))
        make(g, T, sys.argv[4])
