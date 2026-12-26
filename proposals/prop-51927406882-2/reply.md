```hypothesis
Family: label-elm — an extreme learning machine. A fixed, seeded random matrix maps the 64 z-scored pixel-count features to H ReLU hidden units (no training of the first layer; it is a deterministic function of the seed, so reproduce passes trivially), and the read-out is a single closed-form ridge regression to one-hot targets. On optdigits, random ReLU features + ridge is known to reach ~0.98, comparable to gbdt, while inference is exactly one hidden-layer pass (lookup-table friendly): cost should be near label-mlp16's ~8.7k Ir/item, i.e. ~5x cheaper than gbdt's 41.7k at equal or better accuracy. H and lambda are chosen on the tuning split only, then refit on all of train. Failure mode: if no (H, lambda) in the grid beats ~0.965 on the tuning split, the family underfits like linear and should be dropped.
```
```python
"""label-elm: extreme learning machine for label tasks with fixed-size byte items.
Fixed random ReLU features (seeded, never trained) + closed-form ridge read-out.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, single thread)
Hyper-parameters (H, lambda) chosen on the last 20% of train (file order), then refit on all of train.
Weights: int32 magic 0x454C4D31, d, H, C; float32 T[d][256][H] (per-byte table of first-layer
contributions), b1[H] (=0), W2[H][C] (ridge solution), b2[C] (=0)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

SEED = 1
H_GRID = (512, 1024, 2048)
LAM_GRID = (1e-2, 1e-1, 1.0)
MAGIC = 0x454C4D31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_w1(d, H):
    rng = np.random.default_rng(SEED)
    return rng.normal(0.0, 1.0 / math.sqrt(d), (d, H)).astype(np.float32), np.zeros(H, np.float32)


def fit(Z, y, C, H, lam):
    W1, b1 = make_w1(Z.shape[1], H)
    A = np.maximum(Z @ W1 + b1, 0.0).astype(np.float64)
    Y = np.zeros((len(y), C), np.float64)
    Y[np.arange(len(y)), y] = 1.0
    G = A.T @ A + lam * np.eye(H)
    B = np.linalg.solve(G, A.T @ Y)          # H x C
    return W1, b1, B


def main():
    card = json.load(open(sys.argv[1]))
    d, C = card["input"]["bytes"], card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    # ordinal z-score encoding per byte (training values)
    enc = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append((np.arange(256) - mu) / sd)

    def feats(Xa):
        return np.stack([enc[j][Xa[:, j]] for j in range(d)], axis=1).astype(np.float32)

    Z = feats(X)
    ntr = n - max(1, (n * 20) // 100)        # last 20% = tuning split
    Ztr, ytr, Ztu, ytu = Z[:ntr], y[:ntr], Z[ntr:], y[ntr:]

    best, best_acc = None, -1.0
    for H in H_GRID:
        W1, b1, B = fit(Ztr, ytr, C, H, 1.0)  # placeholder lam sweep: refit per lam
        for lam in LAM_GRID:
            W1, b1, B = fit(Ztr, ytr, C, H, lam)
            pred = np.argmax(np.maximum(Ztu @ W1 + b1, 0.0) @ B, axis=1)
            acc = float((pred == ytu).mean())
            if acc > best_acc:
                best_acc, best = acc, (H, lam)
    H, lam = best

    W1, b1, B = fit(Z, y, C, H, lam)          # refit on all of train
    off = 0
    T = np.empty((d, 256, H), np.float32)
    for j in range(d):
        T[j] = enc[j][:, None] * W1[j][None, :]
        off += 1
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += np.ascontiguousarray(T).astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += np.ascontiguousarray(B).astype(np.float32).astype("<f4").tobytes()
    out += np.zeros(C, np.float32).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-elm: fixed random ReLU features + ridge read-out. ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format: int32 magic 0x454C4D31, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (d < 1 || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    if (!acc || !s) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float a = acc[h] > 0.0f ? acc[h] : 0.0f;
            if (a != 0.0f) {
                const float *w = W2 + (long)h * C;
                for (int c = 0; c < C; c++) s[c] += a * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```