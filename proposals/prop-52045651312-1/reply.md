```hypothesis
label-diff: linear lookup-table classifier on raw bytes plus first-differences.
Anomalies (spike, level shift, frequency change) break local smoothness, so first differences
turn them into large outliers that are easy to separate; raw bytes capture level shifts.
Expected: dev accuracy strictly above label-linear at negligible per-item cost (~127 lookups).
Failure: dev accuracy not better than label-linear, or training not byte-deterministic.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, MAX_EPOCHS = 2, 3e-3, 1e-4, 64, 100
D = 64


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
    C = int(card["classes"])
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    VRAW = D * 256
    VDIFF = (D - 1) * 511
    V = VRAW + VDIFF
    W = rng.normal(0.0, 0.01, (V, C)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros(C, np.float32); vb = np.zeros(C, np.float32)
    raw_base = np.arange(D, dtype=np.int64) * 256
    diff_base = VRAW + np.arange(D - 1, dtype=np.int64) * 511
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(600000 / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            raw_idx = raw_base[None, :] + xb.astype(np.int64)
            d16 = xb[:, 1:].astype(np.int16) - xb[:, :-1].astype(np.int16)
            diff_idx = diff_base[None, :] + (d16 + 255).astype(np.int64)
            inds = np.concatenate([raw_idx, diff_idx], axis=1)
            sc = W[inds].sum(axis=1) + b
            sc = sc - sc.max(axis=1, keepdims=True)
            P = np.exp(sc)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yb)), yb] -= 1.0
            P = (P / len(yb)).astype(np.float32)
            gW = np.zeros_like(W)
            np.add.at(gW, inds.ravel(), np.repeat(P, inds.shape[1], axis=0))
            gW += L2 * W
            gb = P.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW
            vW *= 0.999; vW += 0.001 * gW * gW
            W -= LR * (mW / (1.0 - 0.9 ** t)) / (np.sqrt(vW / (1.0 - 0.999 ** t)) + 1e-8)
            mb *= 0.9; mb += 0.1 * gb
            vb *= 0.999; vb += 0.001 * gb * gb
            b -= LR * (mb / (1.0 - 0.9 ** t)) / (np.sqrt(vb / (1.0 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x44494646, D, 0, C)
    out += np.ascontiguousarray(W, dtype="<f4").tobytes()
    out += np.ascontiguousarray(b, dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    uint32_t k = (uint32_t)buf[*pos] | ((uint32_t)buf[*pos + 1] << 8) |
                 ((uint32_t)buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {(unsigned char)(k & 255), (unsigned char)(k >> 8 & 255),
                          (unsigned char)(k >> 16 & 255), (unsigned char)(k >> 24)};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44494646) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 0 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long VRAW = (long)d * 256;
    long VDIFF = (long)(d - 1) * 511;
    long V = VRAW + VDIFF;
    if (nw != 16 + 4L * (V * (long)C + (long)C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + V * (long)C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float s0 = b1[0], s1 = b1[1];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            long base = (long)j * 256 + (long)v;
            s0 += T[base * 2];
            s1 += T[base * 2 + 1];
        }
        for (int j = 0; j < d - 1; j++) {
            int diff = (int)xi[j + 1] - (int)xi[j];
            int kk = diff + 255;
            if (kk < 0) kk = 0; if (kk > 510) kk = 510;
            long base = VRAW + (long)j * 511 + (long)kk;
            s0 += T[base * 2];
            s1 += T[base * 2 + 1];
        }
        unsigned char best = (s1 > s0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```