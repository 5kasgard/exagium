```hypothesis
Family: label-delta — a per-position linear "table" model over raw byte values AND first differences
(x[j+1]-x[j]) of consecutive samples, trained as a softmax logistic regression.

Why it should beat label-linear here: the injected anomalies are temporal events — an isolated
spike, a level shift, a frequency change — that live in the derivative of the signal, not in any
single sample's marginal distribution. A plain per-byte table (label-linear) sees each byte
independently and cannot express "this sample deviates from its neighbours". Adding a second table
indexed by the local difference gives the model exactly the spike/shift/frequency features while
keeping the table (weightless-at-inference) format: inference is still one lookup + add per byte,
so cost per item is about 2x label-linear, far below any NN or kNN family.

Failure signature: if dev accuracy of label-delta does not exceed label-linear's (and the
majority floor 0.895), then the anomalies are not detectable from local first differences and this
family should be dropped.
```

```python
"""label-delta: per-position linear tables over raw bytes and first differences for fixed-size
byte label tasks.  ./train.py card.json train.in train.key weights.bin  (deterministic, seed 1).
Each position j contributes A[j][x_j][c] and (for j<d-1) B[j][x_{j+1}-x_j][c] to class score c,
plus a bias.  Full-batch Adam on softmax cross-entropy, float64, L2 regularisation.
Weights: int32 magic 0x444C5431, d, C; float32 A[d][256][C], B[d-1][511][C], bias[C].
"""
import json
import struct
import sys

import numpy as np

SEED = 1
ITERS, LR, L2 = 400, 0.05, 1e-3
MAGIC = 0x444C5431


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    assert X.shape[0] == n

    Xi = X.astype(np.int32)                    # raw byte indices 0..255
    Di = np.diff(X.astype(np.int16), axis=1).astype(np.int32) + 255  # 0..510
    Y = np.eye(C, dtype=np.float64)[y]

    A = np.zeros((d, 256, C))
    B = np.zeros((d - 1, 511, C))
    b = np.zeros(C)
    mA, vA = np.zeros_like(A), np.zeros_like(A)
    mB, vB = np.zeros_like(B), np.zeros_like(B)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    b1c, b2c = 0.9, 0.999

    cols = np.arange(d)
    for t in range(1, ITERS + 1):
        S = A[Xi, cols[None, :], :].sum(axis=1) + B[Di, np.arange(d - 1)[None, :], :].sum(axis=1) + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)

        gA = np.zeros_like(A)
        gB = np.zeros_like(B)
        gb = (P - Y).sum(axis=0)
        for c in range(C):
            r = (P[:, c] - Y[:, c]) / n
            for j in range(d):
                gA[j, :, c] = np.bincount(Xi[:, j], weights=r, minlength=256)
            for j in range(d - 1):
                gB[j, :, c] = np.bincount(Di[:, j], weights=r, minlength=511)
        gA += L2 * A
        gB += L2 * B

        for p, g, m, v in ((A, gA, mA, vA), (B, gB, mB, vB), (b, gb, mb, vb)):
            m *= b1c
            m += (1 - b1c) * g
            v *= b2c
            v += (1 - b2c) * g * g
            p -= LR * (m / (1 - b1c ** t)) / (np.sqrt(v / (1 - b2c ** t)) + 1e-8)

    out = struct.pack("<3i", MAGIC, d, C)
    out += A.astype("<f4").tobytes()
    out += B.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-delta inference: ./infer weights.bin in.rec N
 * Score(x)[c] = bias[c] + sum_j A[j][x_j][c] + sum_j B[j][x_{j+1}-x_j][c]; argmax, first max wins.
 * Weights: int32 magic 0x444C5431, d, C; float32 A[d][256][C], B[d-1][511][C], bias[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x444C5431
#define DBINS 511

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24 != 0) { /* placeholder */ }
    int32_t magic = (int32_t)((uint32_t)wb[0] | (uint32_t)wb[1] << 8 | (uint32_t)wb[2] << 16 | (uint32_t)wb[3] << 24);
    int d = (int)((uint32_t)wb[4] | (uint32_t)wb[5] << 8 | (uint32_t)wb[6] << 16 | (uint32_t)wb[7] << 24);
    int C = (int)((uint32_t)wb[8] | (uint32_t)wb[9] << 8 | (uint32_t)wb[10] << 16 | (uint32_t)wb[11] << 24);
    if (magic != MAGIC || d < 2 || d > 65536 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long expect = 12 + 4L * ((long)d * 256 * C + (long)(d - 1) * DBINS * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *A = (const float *)(wb + 12);
    const float *B = A + (long)d * 256 * C;
    const float *bias = B + (long)(d - 1) * DBINS * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    unsigned char ob = 0;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = (uint32_t)x[pos] | (uint32_t)x[pos + 1] << 8 | (uint32_t)x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        pos += 4;
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        const unsigned char *xi = x + pos; pos += k;
        for (int c = 0; c < C; c++) sc[c] = bias[c];
        for (int j = 0; j < d; j++) {
            int dv = (int)xi[j + 1] - (int)xi[j] + 255; /* j+1 < d since d >= 2 and j < d-1 */
            if (j < d - 1) {
                const float *a = A + ((long)j * 256 + xi[j]) * C;
                const float *bb = B + ((long)j * DBINS + dv) * C;
                for (int c = 0; c < C; c++) sc[c] += a[c] + bb[c];
            } else {
                const float *a = A + ((long)j * 256 + xi[j]) * C;
                for (int c = 0; c < C; c++) sc[c] += a[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        ob = best;
        put_rec(stdout, &ob, 1);
    }
    free(sc); free(wb); free(x);
    return 0;
}
```