```hypothesis
Family: label-poly2lut — second-order (pixel-pair) polynomial features + multinomial logistic, exported as tables.
Why: optdigits digits are distinguished by joint ink patterns (strokes, holes) that a linear z-scored model misses
(label-linear only 0.9613), but full quadratic machines are expensive. Selecting the top-512 pixel pairs by
one-vs-rest F-score on the tuning split keeps only informative conjunctions, so training is ordinary softmax
regression on 64 + 512 features and inference is ~512 multiply-accumulates over a 10-class table.
Expected: accuracy near the poly/probe range (0.98+) while staying ~4x cheaper per item than label-gbdt
(41743 Ir), i.e. beat 0.9791 at <15k instructions/item.
Falsified if: dev accuracy stays at or below label-mlp16 (0.9770) or the cost per item exceeds label-gbdt's.
```
```python
"""label-poly2lut: selected pixel-pair (quadratic) features + multinomial logistic for fixed-size byte label items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Pixels are z-scored (train stats); the top-KPAIR pixel pairs (i<j) by one-vs-rest ANOVA F-score are chosen on the
tuning split only (last 20% of train.in in file order), then a softmax classifier is trained with Adam on all of
train over [z-scored pixels, selected pair products]. Weights file (little-endian):
int32 magic 0x504C3230, d, K, C; int32 pa[K], pb[K]; float32 pmu[d], pinv[d]; float32 Wp[K][C], W0[d][C], b[C].
Feature k = z[pa[k]] * z[pb[k]]; class score = b + W0^T z + Wp^T f."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x504C3230
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, KPAIR = 1, 3e-3, 1e-4, 64, 600000, 100, 512


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fscores(F, yt, C):
    m = F.shape[0]
    Y1 = np.zeros((m, C))
    Y1[np.arange(m), yt] = 1.0
    cnt = Y1.sum(0)
    cnt = np.maximum(cnt, 1.0)
    mean_c = (Y1.T @ F) / cnt[:, None]
    e2 = (Y1.T @ (F * F)) / cnt[:, None]
    var_c = np.maximum(e2 - mean_c ** 2, 0.0)
    overall = F.mean(0)
    B = (cnt[:, None] * (mean_c - overall) ** 2).sum(0)
    Wv = (cnt[:, None] * var_c).sum(0)
    return B / (Wv / max(m, 1) + 1e-12)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    mu = X.mean(0).astype(np.float64)
    sd = X.std(0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float64)

    # tuning split: last 20% of train.in in file order -> choose the pair set there only
    ntr = n - n // 5
    Zt, yt = Z[ntr:], y[ntr:]
    iu = np.triu_indices(d, 1)
    P = Zt[:, iu[0]] * Zt[:, iu[1]]          # tuning-split pair products, shape (ntr, d*(d-1)/2)
    Fs = fscores(P, yt, C)
    K = min(KPAIR, Fs.shape[0])
    order = np.argsort(-Fs, kind="stable")[:K]
    pa, pb = iu[0][order], iu[1][order]

    Zp = Z[:, pa] * Z[:, pb]
    Zfull = np.concatenate([Z, Zp], axis=1).astype(np.float32)
    n, k = Zfull.shape

    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        for s in range(0, n, BATCH):        # file order, no shuffling needed for a convex model
            idx = np.arange(s, min(s + BATCH, n))
            zb, yy = Zfull[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                Pp = np.exp(S)
                Pp /= Pp.sum(axis=1, keepdims=True)
                Pp[np.arange(len(yy)), yy] -= 1.0
                return (Pp / len(yy)).astype(np.float32)

            g = sg(zb @ W + b)
            gW = zb.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", MAGIC, d, K, C)
    out += pa.astype("<i4").tobytes() + pb.astype("<i4").tobytes()
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += W[d:].astype("<f4").tobytes()    # Wp: K x C
    out += W[:d].astype("<f4").tobytes()    # W0: d x C
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2lut inference: ./infer weights.bin in.rec N
 * Reads the weights format from train.py; each input record is d bytes; output is one byte, the argmax class. */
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
    int32_t magic = (int32_t)(wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24);
    int32_t hd[3];
    memcpy(hd, wb + 4, 12);
    int d = hd[0], K = hd[1], C = hd[2];
    if (magic != 0x504C3230 || d < 1 || d > 65536 || K < 0 || K > 1000000 || C < 1 || C > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expect = 16 + 8L * K + 8L * d + 4L * (long)K * C + 4L * (long)d * C + 4L * C;
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const int32_t *pa = (const int32_t *)(wb + 16), *pb = pa + K;
    const float *pmu = (const float *)(pb + K), *pinv = pmu + d;
    const float *Wp = pinv + d, *W0 = Wp + (long)K * C, *bb = W0 + (long)d * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = ((float)xi[j] - pmu[j]) * pinv[j];
        for (int c = 0; c < C; c++) s[c] = bb[c];
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            const float *w = W0 + (long)j * C;
            for (int c = 0; c < C; c++) s[c] += zj * w[c];
        }
        for (int q = 0; q < K; q++) {
            float f = z[pa[q]] * z[pb[q]];
            const float *w = Wp + (long)q * C;
            for (int c = 0; c < C; c++) s[c] += f * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```