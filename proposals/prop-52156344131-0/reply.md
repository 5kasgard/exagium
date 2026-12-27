```hypothesis
Family: "feat-lin3" — an integer handcrafted-feature table classifier. For each position j we compute three deterministic
integer features from the raw bytes: raw sample, first difference (x[j]-x[j-1]), and centered second difference
(2x[j]-x[j-1]-x[j+1]), each quantized by fixed integer offsets into exact bins (no float quantization, so train and C agree
bit-exactly). A multinomial logistic regression is trained on the one-hot expansion, exported as per-(position, feature, bin)
score tables. Spikes give huge second differences, level shifts give sustained first differences, and the per-position tables
absorb the sinusoid phase structure, so this should beat raw-pixel linear (0.9595) at similar or lower cost (~3 table adds
per byte, a few thousand instructions/item). If dev accuracy lands near the majority floor (0.895) or below label-linear,
the residual features are not carrying signal and the family fails.
```

```python
"""feat-lin3: per-position integer feature tables + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG, single thread)
Features per position j (integer, exact): f0 = x[j]; f1 = x[j]-x[j-1] (edge replicate);
f2 = 2x[j]-x[j-1]-x[j+1]. Bins: f0 offset 0 (256), f1 offset 255 (511), f2 offset 510 (1021).
Weights: int32 magic 0x314C4633, d, C; float32 T0[d][256][C], T1[d][511][C], T2[d][1021][C], b[C]."""
import json, struct, sys

import numpy as np

D, ITERS, LR, L2 = 64, 500, 0.1, 3e-5
NB = (256, 511, 1021)
OFF = (0, 255, 510)
MAGIC = 0x314C4633  # "3FL1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d_card = card["input"]["bytes"]
    assert d_card == D, "this family is built for 64-byte windows"
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, C = X.shape[0], card["classes"]
    x = X.astype(np.int32)
    prev = np.concatenate([x[:, :1], x[:, :-1]], axis=1)
    nxt = np.concatenate([x[:, 1:], x[:, -1:]], axis=1)
    feats = [x, x - prev, 2 * x - prev - nxt]
    idx = [np.clip(feats[i] + OFF[i], 0, NB[i] - 1) for i in range(3)]
    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    T = [np.zeros((D, NB[i], C), np.float64) for i in range(3)]
    b = np.zeros(C, np.float64)
    mT = [np.zeros_like(t) for t in T]; vT = [np.zeros_like(t) for t in T]
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    cols = np.arange(D)
    for t in range(1, ITERS + 1):
        s = np.tile(b, (n, 1))
        for i in range(3):
            s += T[i][cols[None, :], idx[i]].sum(axis=1)  # (n, D, C) gather -> (n, C)
        s -= s.max(axis=1, keepdims=True)
        P = np.exp(s); P /= P.sum(axis=1, keepdims=True)
        g = (P - Y) / n
        for i in range(3):
            for j in range(D):
                gi = np.zeros((NB[i], C), np.float64)
                np.add.at(gi, idx[i][:, j], g)
                gi += L2 * T[i][j]
                mT[i][j] *= 0.9; mT[i][j] += 0.1 * gi
                vT[i][j] *= 0.999; vT[i][j] += 0.001 * gi * gi
                T[i][j] -= LR * (mT[i][j] / (1 - 0.9 ** t)) / (np.sqrt(vT[i][j] / (1 - 0.999 ** t)) + 1e-8)
        gb = g.sum(axis=0)
        mb *= 0.9; mb += 0.1 * gb
        vb *= 0.999; vb += 0.001 * gb * gb
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, D, C)
    for i in range(3):
        out += T[i].astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-lin3: ./infer weights.bin in.rec N — three integer features per position, table-accumulated scores.
 * Weights: magic 0x314C4633, d, C, then float32 T0[d][256][C], T1[d][511][C], T2[d][1021][C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NB0 256
#define NB1 511
#define NB2 1021
#define OFF1 255
#define OFF2 510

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
    int32_t magic, d, C;
    if (nw < 12 || memcmp(wb, &magic, 0), memcpy(&magic, wb, 4), magic != 0x314C4633) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (d < 1 || d > 4096 || C < 1 || C > 256 ||
        nw != 12L + 4L * ((long)d * (NB0 + NB1 + NB2) * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T0 = (const float *)(wb + 12);
    const float *T1 = T0 + (long)d * NB0 * C;
    const float *T2 = T1 + (long)d * NB1 * C;
    const float *bias = T2 + (long)d * NB2 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float acc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = bias[c];
        int p = xi[0], nxv = xi[1 % d];
        for (int j = 0; j < d; j++) {
            int cur = xi[j];
            int prv = j > 0 ? xi[j - 1] : xi[0];
            int nxt = j + 1 < d ? xi[j + 1] : xi[d - 1];
            int f0 = cur;
            int f1 = cur - prv + OFF1; if (f1 < 0) f1 = 0; if (f1 >= NB1) f1 = NB1 - 1;
            int f2 = 2 * cur - prv - nxt + OFF2; if (f2 < 0) f2 = 0; if (f2 >= NB2) f2 = NB2 - 1;
            const float *t0 = T0 + ((long)j * NB0 + f0) * C;
            const float *t1 = T1 + ((long)j * NB1 + f1) * C;
            const float *t2 = T2 + ((long)j * NB2 + f2) * C;
            for (int c = 0; c < C; c++) acc[c] += t0[c] + t1[c] + t2[c];
            (void)p; (void)nxv;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```