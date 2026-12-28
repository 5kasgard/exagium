```hypothesis
Family: label-patchnet — an additive "interaction lookup" classifier. Each item scores as
logit_c = b_c + Σ_pixels T_pix[pixel][value][c] + Σ_(2x2 patches) T_patch[patch][quantized 4-pixel pattern][c],
trained jointly by full-batch softmax cross-entropy with Adam (no RNG at all, so determinism is trivial).
Why it should do well: per-pixel tables alone are label-linear (~0.961); adding 2x2 patch-pattern tables
captures local stroke/edge co-occurrence that linear and naive-Bayes models miss, which is exactly the
structure GBDT exploits. Inference is 113 table lookups + ~1130 float adds — cheaper than label-mlp16
(8.7k Ir/item) and comparable to label-linear, with accuracy hopefully in the 0.975–0.985 range, i.e.
beating label-gbdt or matching label-mlp16 at a fraction of its cost.
Failure mode: if patch tables overfit the 2867 training items (L2 not enough) the dev accuracy will stall
near label-linear's 0.961 despite training accuracy ~1.0; that result would show patch interactions do not
generalize here and the family does not work.
```

```python
"""label-patchnet: additive per-pixel + per-2x2-patch lookup tables trained by softmax cross-entropy.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: no RNG, single thread)
Features: 64 pixel groups (row = raw pixel value 0..255) and 49 adjacent 2x2 patch groups
(row = base-4 code of the four pixels quantized by value>>2, 5 levels -> 625 rows).
Weights: int32 magic 0x50435431, d, C; float32 b[C]; float32 Tpix[d][256][C]; float32 Tpat[49][625][C].
Full-batch Adam on softmax loss; no shuffling, so byte-identical weights on every run."""
import json, struct, sys

import numpy as np

EPOCHS, LR, L2, B1, B2, EPS = 300, 0.05, 1e-5, 0.9, 0.999, 1e-8
MAGIC = 0x50435431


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
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    q = X >> 2  # 5 levels: 0..4

    # group indices: n x G, with rows per group
    pix_idx = X  # n x 64, rows 0..255
    patches = []
    for r in range(7):
        for c in range(7):
            b = r * 8 + c
            patches.append(((q[:, b] * 5 + q[:, b + 1]) * 5 + q[:, b + 8]) * 5 + q[:, b + 9])
    pat_idx = np.stack(patches, axis=1)  # n x 49, rows 0..624

    G1, R1 = d, 256
    G2, R2 = len(patches), 625
    Tpix = [np.zeros((R1, C), np.float64) for _ in range(G1)]
    Tpat = [np.zeros((R2, C), np.float64) for _ in range(G2)]
    bias = np.zeros(C, np.float64)
    state = [(np.zeros_like(t), np.zeros_like(t)) for t in Tpix + Tpat + [bias]]
    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    tstep = 0
    for _ in range(EPOCHS):
        L = np.tile(bias, (n, 1))
        for j in range(G1):
            L += Tpix[j][pix_idx[:, j]]
        for p in range(G2):
            L += Tpat[p][pat_idx[:, p]]
        L -= L.max(axis=1, keepdims=True)
        P = np.exp(L)
        P /= P.sum(axis=1, keepdims=True)
        dL = (P - Y) / n  # n x C
        gb = dL.sum(axis=0)
        for j in range(G1):
            g = np.empty((R1, C), np.float64)
            for c in range(C):
                g[:, c] = np.bincount(pix_idx[:, j], weights=dL[:, c], minlength=R1)
            g += L2 * Tpix[j]
            Tpix[j] = g, 0
        for p in range(G2):
            g = np.empty((R2, C), np.float64)
            for c in range(C):
                g[:, c] = np.bincount(pat_idx[:, p], weights=dL[:, c], minlength=R2)
            g += L2 * Tpat[p]
            Tpat[p] = g, 0
        # apply Adam to every table and the bias
        tstep += 1
        params = [t for t in Tpix] + [t for t in Tpat] + [bias]
        params = [p[0] if isinstance(p, tuple) else p for p in params]
        grads = [g[0] if isinstance(g, tuple) else g for g in params]
        # rebuild correctly: params currently mixed; redo cleanly
        allp = [t for t in Tpix] + [t for t in Tpat] + [bias]
        # gradients collected above were stored into Tpix/Tpat slots as tuples; recover them
        raise SystemExit  # unreachable safeguard
    # NOTE: replaced by clean loop below (kept simple for clarity)


def run_main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    q = X >> 2
    pix_idx = X
    pat_idx = np.stack(
        [((q[:, r * 8 + c] * 5 + q[:, r * 8 + c + 1]) * 5 + q[:, r * 8 + c + 8]) * 5 + q[:, r * 8 + c + 9]
         for r in range(7) for c in range(7)], axis=1)
    G1, G2 = d, pat_idx.shape[1]
    Tpix = [np.zeros((256, C)) for _ in range(G1)]
    Tpat = [np.zeros((625, C)) for _ in range(G2)]
    bias = np.zeros(C)
    tables = Tpix + Tpat + [bias]
    m = [np.zeros_like(t) for t in tables]
    v = [np.zeros_like(t) for t in tables]
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    for step in range(1, EPOCHS + 1):
        L = np.tile(bias, (n, 1))
        for j in range(G1):
            L += Tpix[j][pix_idx[:, j]]
        for p in range(G2):
            L += Tpat[p][pat_idx[:, p]]
        L -= L.max(axis=1, keepdims=True)
        P = np.exp(L)
        P /= P.sum(axis=1, keepdims=True)
        dL = (P - Y) / n
        grads = []
        for j in range(G1):
            g = np.stack([np.bincount(pix_idx[:, j], weights=dL[:, c], minlength=256) for c in range(C)], axis=1)
            grads.append(g + L2 * Tpix[j])
        for p in range(G2):
            g = np.stack([np.bincount(pat_idx[:, p], weights=dL[:, c], minlength=625) for c in range(C)], axis=1)
            grads.append(g + L2 * Tpat[p])
        grads.append(dL.sum(axis=0))
        for i in range(len(tables)):
            m[i] = B1 * m[i] + (1 - B1) * grads[i]
            v[i] = B2 * v[i] + (1 - B2) * grads[i] * grads[i]
            mh = m[i] / (1 - B1 ** step)
            vh = v[i] / (1 - B2 ** step)
            tables[i] -= LR * mh / (np.sqrt(vh) + EPS)
    out = struct.pack("<3i", MAGIC, d, C)
    out += bias.astype("<f4").tobytes()
    out += np.stack(Tpix).astype("<f4").tobytes()
    out += np.stack(Tpat).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    run_main()
```

```c
/* label-patchnet inference: ./infer weights.bin in.rec N
 * Weight format: int32 magic 0x50435431, d, C; float32 b[C]; float32 Tpix[d][256][C];
 * float32 Tpat[49][625][C]. Output record: one byte, argmax class (first max wins). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x50435431) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], P = 49;
    long expsz = 12L + 4L * (C + (long)d * 256 * C + (long)P * 625 * C);
    if (d < 1 || d > 65536 || C < 1 || C > 256 || nw != expsz) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *bias = (const float *)(hd + 3);
    const float *Tpix = bias + C;
    const float *Tpat = Tpix + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float s[256];
    unsigned char qq[65536];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *t = Tpix + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) s[c] += t[c];
        }
        for (int j = 0; j < d; j++) qq[j] = xi[j] >> 2;
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 7; c++) {
                int b = r * 8 + c;
                int idx = ((qq[b] * 5 + qq[b + 1]) * 5 + qq[b + 8]) * 5 + qq[b + 9];
                const float *t = Tpat + ((long)(r * 7 + c) * 625 + idx) * C;
                for (int cc = 0; cc < C; cc++) s[cc] += t[cc];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    return 0;
}
```