```hypothesis
Family: label-gam2 — a cyclic-boosted Generalized Additive Model with pairwise interactions (GA2M / EBM-style). Each byte column gets a 256-entry score table (the card already gives 255 training-quantile bins for ordinals and category indices for categoricals, 255 = unseen/zero contribution); 10 fixed feature pairs get 256x256 interaction tables. Training is deterministic cyclic Newton boosting on binned gradients (no RNG, so byte-identical weights are trivial). Inference is just d + P table lookups plus an add per item, so cost per item should be an order of magnitude below label-gbdt (~<1000 Ir/item) while interactions between age/hours/education-type features capture most of what boosted trees learn on Adult; GAMs with pairs typically reach ~0.86 on this split, i.e. matching label-gbdt at a fraction of the cost. If dev accuracy lands well below label-linear (<0.85) it shows binned additive structure is insufficient here and the family fails.
```

```python
"""label-gam2: cyclic-boosted GAM with pairwise interactions for binary label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Each byte column (already 255 quantile bins for ordinals / category index for categoricals; 255 = unseen) gets a
256-entry score table; 10 fixed column pairs get 256x256 interaction tables. Cyclic Newton boosting on binned
gradient/hessian sums, no randomness. Weights: int32 magic 0x45424D31, d, C, P; float32 base; P pairs (2 x int32);
d x 256 float32 feature tables; P x 65536 float32 pair tables (pair table indexed by b1*256+b2)."""
import json, struct, sys

import numpy as np

ROUNDS, LR_F, LR_P, LAM, CLIP = 100, 0.15, 0.10, 1.0, 4.0
PAIRS = [(0, 2), (0, 4), (0, 10), (0, 11), (0, 12), (2, 4), (2, 10), (2, 12), (4, 10), (10, 12)]
MAGIC = 0x45424D31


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
    if C != 2:
        raise SystemExit("label-gam2 supports 2 classes")
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    pairs = [(a, b) for a, b in PAIRS if a < d and b < d]
    P = len(pairs)
    pk = [X[:, a].astype(np.int32) * 256 + X[:, b] for a, b in pairs]

    pos = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
    base = math_logit = float(np.log(pos / (1 - pos)))
    S = np.zeros((d, 256), np.float64)
    SP = np.zeros((P, 65536), np.float64)
    s = np.full(n, base)

    def sig(v):
        return 1.0 / (1.0 + np.exp(-np.clip(v, -30.0, 30.0)))

    for _ in range(ROUNDS):
        for f in range(d):
            p = sig(s)
            g, h = p - y, np.maximum(p * (1 - p), 1e-6)
            G = np.bincount(X[:, f], weights=g, minlength=256)[:256]
            Hs = np.bincount(X[:, f], weights=h, minlength=256)[:256]
            upd = np.clip(-G / (Hs + LAM), -CLIP, CLIP)
            upd[255] = 0.0
            delta = LR_F * upd
            s += delta[X[:, f]]
            S[f] += delta
        for k in range(P):
            p = sig(s)
            g, h = p - y, np.maximum(p * (1 - p), 1e-6)
            G = np.bincount(pk[k], weights=g, minlength=65536)[:65536]
            Hs = np.bincount(pk[k], weights=h, minlength=65536)[:65536]
            upd = np.clip(-G / (Hs + LAM), -CLIP, CLIP)
            upd[255 * 256 + 255] = 0.0
            delta = LR_P * upd
            s += delta[pk[k]]
            SP[k] += delta

    out = struct.pack("<4if", MAGIC, d, C, P, base)
    for a, b in pairs:
        out += struct.pack("<2i", a, b)
    out += S.astype("<f4").tobytes() + SP.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-gam2: boosted GAM with pairwise interactions. ./infer weights.bin in.rec N
 * Score = base + sum_f T_f[x[f]] + sum_p TP_p[x[f1]*256 + x[f2]]; output argmax (binary). See train.py for format. */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(w, "EBM1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, C, P; float base;
    memcpy(&d, w + 4, 4); memcpy(&C, w + 8, 4); memcpy(&P, w + 12, 4); memcpy(&base, w + 16, 4);
    if (d < 1 || d > 4096 || C != 2 || P < 0 || P > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expect = 20 + 8L * P + 1024L * d + 262144L * P;
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const int32_t *pr = (const int32_t *)(w + 20);
    const float *T = (const float *)(w + 20 + 8L * P);
    const float *TP = T + 256L * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double s = base;
        for (int j = 0; j < d; j++) s += T[(long)j * 256 + xi[j]];
        for (int p = 0; p < P; p++) {
            int32_t f1 = pr[2 * p], f2 = pr[2 * p + 1];
            s += TP[(long)p * 65536 + (long)xi[f1] * 256 + xi[f2]];
        }
        unsigned char best = s > 0.0f ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```