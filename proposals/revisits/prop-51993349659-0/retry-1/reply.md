```hypothesis
Family: label-elm — an extreme-learning-machine classifier: a fixed random ReLU feature layer over
z-scored pixels plus a direct linear skip, read out by exact closed-form ridge regression (no SGD).
Why it should do well: optdigits is small (2867 items, 64 ordinal pixels), so a wide random feature
map (H up to 1024) with an exact L2 solve fits the data tightly without optimization noise; the skip
connection keeps the strong linear signal; the whole model exports into per-byte lookup tables, so
inference is 64 table adds + one H*C pass (~30-110k Ir/item, same order as label-mlp16, cheaper than
label-gbdt). (H, lambda) are chosen only on the last 20% of train.in, then refit on all of train.
Determinism: fixed seed for the random layer; single-thread BLAS; exact linear solve, so two runs
give byte-identical weights.
Falsification: if tuned ELM dev accuracy stays at or below label-mlp16 (0.977) / label-gbdt
(0.9791), or tuning is unstable across (H, lambda), the family does not pay for itself here.
```

```python
"""label-elm: extreme learning machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Fixed random ReLU layer over z-scored pixels + direct linear skip, read out by exact ridge regression.
(H, lambda) are chosen on the tuning split (last 20% of train.in, file order), then refit on all train.
Weights: int32 magic 0x454C4D31, d, H, C; float32 T[d][256][H+C], b1[H+C], W2[H][C].
Per-byte tables fold both the random-feature pre-activations (first H columns) and the direct linear
skip (last C columns); infer adds the tables, applies ReLU to the first H accumulators, and adds the
last C accumulators directly to the logits."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

SEED = 1
HS = (256, 512, 1024)
LAMS = (0.03, 0.1, 0.3, 1.0, 3.0)
MAGIC = 0x454C4D31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit(X, y, H, lam, seed):
    """Return (mu, sd, W1, b1h, B): scaler, random layer, ridge solution (rows: d pixels, H hidden, 1 bias)."""
    rng = np.random.default_rng(seed)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0)
    sd = np.where(sd == 0.0, 1.0, sd)
    Z = (X - mu) / sd
    d = Z.shape[1]
    W1 = rng.standard_normal((H, d)) / math.sqrt(d)
    b1 = 0.1 * rng.standard_normal(H)
    Fh = np.maximum(Z @ W1.T + b1, 0.0)
    F = np.concatenate([Z, Fh, np.ones((len(Z), 1))], axis=1)
    Y = np.eye(y.max() + 1)[y]
    A = F.T @ F
    p = F.shape[1]
    reg = lam * np.eye(p)
    reg[-1, -1] = 0.0  # leave the bias unpenalized
    B = np.linalg.solve(A + reg, F.T @ Y)
    return mu, sd, W1, b1, B


def predict(mu, sd, W1, b1, B, X):
    Z = (X - mu) / sd
    Fh = np.maximum(Z @ W1.T + b1, 0.0)
    F = np.concatenate([Z, Fh, np.ones((len(Z), 1))], axis=1)
    return np.argmax(F @ B, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    ntr = n - n // 5  # tuning split: last 20% in file order

    best = None
    for H in HS:
        for lam in LAMS:
            m = fit(X[:ntr], y[:ntr], H, lam, SEED)
            acc = float((predict(*m, X[ntr:]) == y[ntr:]).mean())
            if best is None or (-acc, H, lam) < best[0]:
                best = ((-acc, H, lam), H, lam)
    H, lam = best[1], best[2]

    mu, sd, W1, b1h, B = fit(X, y, H, lam, SEED)
    W = H + C
    T = np.empty((d, 256, W), np.float32)
    for j in range(d):
        ztab = (np.arange(256, dtype=np.float64) - mu[j]) / sd[j]
        vec = np.concatenate([W1[:, j], B[j, :]])  # (H+C,)
        T[j] = (ztab[:, None] * vec[None, :]).astype(np.float32)
    b1full = np.concatenate([b1h, B[d + H]]).astype(np.float32)
    W2 = B[d:d + H, :].astype(np.float32)
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += np.ascontiguousarray(T).astype("<f4").tobytes()
    out += b1full.astype("<f4").tobytes()
    out += np.ascontiguousarray(W2).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-elm inference: ./infer weights.bin in.rec N
 * Random-ReLU-feature + linear-skip ELM exported as per-byte tables.
 * Format: int32 magic 0x454C4D31, d, H, C; float32 T[d][256][H+C], b1[H+C], W2[H][C].
 * acc = b1 + sum_j T[j][x_j]; logits_c = acc[H+c] + sum_u relu(acc[u]) * W2[u][c].
 * Output: one byte per record, the argmax class (first max wins). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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
    if (N < 0) { fprintf(stderr, "bad N\n"); return 2; }
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x454C4D31) { fprintf(stderr, "bad weights\n"); return 3; }
    long d = hd[1], H = hd[2], C = hd[3];
    if (d < 1 || d > 4096 || H < 1 || H > 65536 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long W = H + C;
    if (nw != 16 + 4L * (d * 256 * W + W + H * C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4), *b1 = T + d * 256 * W, *W2 = b1 + W;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    if (!acc || !s) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != d) { fprintf(stderr, "item %ld is %u bytes, not %ld\n", i, k, d); return 3; }
        for (long w = 0; w < W; w++) acc[w] = b1[w];
        for (long j = 0; j < d; j++) {
            const float *t = T + (j * 256 + xi[j]) * W;
            for (long w = 0; w < W; w++) acc[w] += t[w];
        }
        for (long c = 0; c < C; c++) s[c] = acc[H + c];
        for (long u = 0; u < H; u++) {
            float h = acc[u] > 0.0f ? acc[u] : 0.0f;
            if (h != 0.0f) {
                const float *w2 = W2 + u * C;
                for (long c = 0; c < C; c++) s[c] += h * w2[c];
            }
        }
        unsigned char best = 0;
        for (long c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```