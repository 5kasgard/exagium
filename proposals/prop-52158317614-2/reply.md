```hypothesis
Family: label-elm — an extreme learning machine (random ReLU features + closed-form ridge readout). Random first-layer weights from a fixed seed map z-scored pixels to H ReLU features; the classifier is solved exactly by one regularized normal-equations solve, so training is deterministic, seed-only, and fast (no epochs, no Adam). On 8x8 digits with 2867 samples, ~768 random ReLU features + ridge typically reach ~0.97-0.98, i.e. around or above label-gbdt's 0.9791, with inference cost (~64x768 table adds + 768x10 dot) comparable to or below gbdt's 41743 Ir/item. All standardization/bias terms are folded into the exported per-byte tables so infer.c is a pure table walk. Failure mode: if dev accuracy lands below ~0.965 (random features too weak for this sample size), the family does not help and should be dropped.
```
```python
"""label-elm: extreme learning machine for label tasks with fixed-size byte items.
Random ReLU feature layer (fixed seed) + closed-form ridge readout (normal equations).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, single thread, no epochs)
Weights format: int32 magic 0x454C4D31, d, H, C; float32 T[d][256][H] (pixel-value -> pre-activation
contribution, z-score and layer-1 weights folded in), float32 b1[H], float32 U[H][C], float32 db[C]."""
import json, math, os, struct, sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np

SEED, H, LAM = 7, 768, 1.0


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
    rng = np.random.default_rng(SEED)

    # z-score each ordinal byte over training data
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float64)

    # random ReLU layer
    W1 = rng.normal(0.0, 1.0 / math.sqrt(d), (d, H))
    b1 = rng.normal(0.0, 0.1, H)
    A1 = Z @ W1 + b1
    Hm = np.maximum(A1, 0.0)
    hm, hs = Hm.mean(axis=0), Hm.std(axis=0)
    hs[hs == 0] = 1.0
    Hs = (Hm - hm) / hs

    # ridge readout with unregularized intercept
    A = np.concatenate([Hs, np.ones((n, 1))], axis=1)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    G = A.T @ A
    R = np.eye(H + 1) * LAM
    R[H, H] = 0.0
    B = np.linalg.solve(G + R, A.T @ Y)

    # fold standardization back: score = H1 @ U + db
    U = (B[:H] / hs[:, None])
    db = B[H] - (hm / hs) @ B[:H]

    # per-byte tables: T[j][v][w] = ((v - mu_j)/sd_j) * W1[j, w]
    ztab = ((np.arange(256)[:, None] - mu[None, :]) / sd[None, :]).astype(np.float32)  # 256 x d
    T = (ztab[:, :, None] * W1[None, :, :].astype(np.float32)).astype(np.float32)      # 256 x d x H
    T = np.ascontiguousarray(np.transpose(T, (1, 0, 2)))                               # d x 256 x H
    out = (struct.pack("<4i", 0x454C4D31, d, H, C)
           + T.astype("<f4").tobytes()
           + b1.astype(np.float32).astype("<f4").tobytes()
           + U.astype(np.float32).astype("<f4").tobytes()
           + db.astype(np.float32).astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-elm: random ReLU features + ridge readout. ./infer weights.bin in.rec N
 * Input records: d bytes. Output record: one byte, the argmax class (first max wins).
 * Format (see train.py): int32 magic 0x454C4D31, d, H, C; float32 T[d][256][H], b1[H], U[H][C], db[C]. */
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
    if (nw < 16 || hd[0] != 0x454C4D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d < 1 || d > 4096 || H < 1 || H > 8192 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * H;
    const float *U = b1 + H, *db = U + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    if (!acc || !s) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < H; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int w = 0; w < H; w++) acc[w] += t[w];
        }
        for (int c = 0; c < C; c++) s[c] = db[c];
        for (int w = 0; w < H; w++) {
            float h = acc[w] > 0.0f ? acc[w] : 0.0f;
            if (h > 0.0f) {
                const float *u = U + (long)w * C;
                for (int c = 0; c < C; c++) s[c] += h * u[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```