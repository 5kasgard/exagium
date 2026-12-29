```hypothesis
Family: label-quad — a per-class quadratic (bilinear) softmax classifier on z-scored pixels:
score_c(x) = x' A_c x + b_c, trained with Adam on softmax cross-entropy, L2-regularized, exported as
the upper triangles of A_c plus per-pixel mean/std so infer.c can z-score with no tables.
Why it should do well: optdigits digits are distinguished by pixel-pair co-occurrence (strokes,
edges, holes); a full quadratic captures exactly those interactions that the linear table model
misses, and prior poly-kernel proposals reached 0.9895 on dev, well above label-gbdt's 0.9791.
Cost is bounded: 64*65/2 = 2080 multiply-adds per class, ~21k MACs/item, so inference should land
near or below label-gbdt's 41743 Ir/item while being more accurate.
Result that would show it does not: dev accuracy at or below label-gbdt (<=0.979) or clearly above
it only at a cost per item well above 41743 Ir (overfit quadratic too slow or too weakly regularized).
```

```python
"""label-quad: per-class quadratic (bilinear) softmax classifier for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread, zero-init)
Each pixel is z-scored with training mean/std. Model: score_c(x) = x' A_c x + b_c with A_c symmetric,
trained by Adam on softmax cross-entropy (L2 on A and b, minibatch 64, epochs min(120, ceil(300000/n))).
Weights: int32 magic 0x51524144, d, 0, C; float32 mu[d], sd[d]; float32 upper triangles A_c[d][d] (P = d(d+1)/2
per class, row-major i<=j, off-diagonals applied twice at inference); float32 b[C]."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x51524144
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-3, 64, 300000, 120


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
    n = X.shape[0]
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    A = np.zeros((C, d, d), np.float32)
    b = np.zeros(C, np.float32)
    mA = np.zeros_like(A); vA = np.zeros_like(A)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    rng = np.random.default_rng(SEED)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Zb = Z[idx]
            yy = y[idx]
            m = Zb.shape[0]
            T = np.matmul(Zb, A)                      # (C, m, d)
            sc = (T * Zb[None]).sum(axis=2).T + b     # (m, C)
            sc = sc - sc.max(axis=1, keepdims=True)
            P = np.exp(sc)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(m), yy] -= 1.0
            g = (P / m).astype(np.float32)            # (m, C)
            dA = np.empty_like(A)
            for c in range(C):
                dA[c] = Zb.T @ (Zb * g[:, c:c + 1])
            dA = dA + dA.transpose(0, 2, 1) + L2 * A
            db = g.sum(axis=0) + L2 * b
            t += 1
            bc1 = 1.0 - 0.9 ** t
            bc2 = 1.0 - 0.999 ** t
            mA *= 0.9; mA += 0.1 * dA
            vA *= 0.999; vA += 0.001 * dA * dA
            A -= LR * (mA / bc1) / (np.sqrt(vA / bc2) + 1e-8)
            mb *= 0.9; mb += 0.1 * db
            vb *= 0.999; vb += 0.001 * db * db
            b -= LR * (mb / bc1) / (np.sqrt(vb / bc2) + 1e-8)

    As = (A + A.transpose(0, 2, 1)) * np.float32(0.5)
    iu = np.triu_indices(d)
    tri = As[:, iu[0], iu[1]].astype("<f4")           # (C, P)
    out = (struct.pack("<4i", MAGIC, d, 0, C)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + tri.tobytes() + b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-quad: per-class quadratic softmax classifier. ./infer weights.bin in.rec N
 * Each input record is d bytes (pixel counts); output is one byte, the argmax class (first max wins).
 * score_c = sum_{i<=j} A_c[i][j] * z_i * z_j * (i==j ? 1 : 2) + b_c, z = (x - mu)/sd.
 * Format: int32 magic 0x51524144, d, 0, C; float32 mu[d], sd[d]; float32 tri[C][P], P=d(d+1)/2; float32 b[C]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x51524144) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[3];
    if (d < 1 || d > 65536 || C < 1 || C > 256) { fprintf(stderr, "bad weights header\n"); return 3; }
    long P = (long)d * (d + 1) / 2;
    if (nw != 16 + 8L * d + 4L * ((long)C * P + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4), *sd = mu + d;
    const float *tri = sd + d, *bb = tri + (long)C * P;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * (long)d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = ((float)xi[j] - mu[j]) / sd[j];
        unsigned char best = 0; float bests = 0.0f;
        for (int c = 0; c < C; c++) {
            const float *a = tri + (long)c * P;
            float s = bb[c];
            long idx = 0;
            for (int ii = 0; ii < d; ii++) {
                float zi = z[ii];
                for (int j = ii; j < d; j++) {
                    float v = a[idx++];
                    s += v * zi * (j == ii ? zi : 2.0f * z[j]);
                }
            }
            if (c == 0 || s > bests) { bests = s; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```