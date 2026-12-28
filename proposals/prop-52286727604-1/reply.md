```hypothesis
Family: label-elm — an Extreme Learning Machine. A fixed random ReLU hidden layer (deterministic seed, exported as per-byte lookup tables like label-linear) with a closed-form ridge solution on top. No iterative optimization: solve is exact and stable, so it should land near the mlp2l accuracy band (0.977–0.986 on similar optdigits features) while inference is one 64->H table-accumulate pass plus an HxC matmul. H and lambda are tuned on the card's tuning split (last 20% of train.in), then refit on all of train, so the exported model adapts capacity to the data. Inference cost with H in 128..1024 is 5k–70k Ir/item, competitive with gbdt's 41743; at H=256 it should undercut it substantially. Failure mode: if tuned dev accuracy stays below label-gbdt's 0.9791 at any H in the grid, random features are too weak here and the family does not work on this task.
```
```python
"""label-elm: Extreme Learning Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Random ReLU hidden layer (frozen, seed 1) + closed-form ridge (multiclass, one-hot targets). Ordinal bytes are
z-scored per column via a 256-entry table so C never sees raw floats. H and lambda are chosen on the tuning
split (last 20% of train.in, file order), then the final model is refit on all of train.
Weights format: int32 magic 0x314D4C45 ("ELM1"), d, H, C; float32 T[d][256][H] (per-byte contribution to hidden
pre-activation), b1[H]; float32 W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
H_GRID = [128, 256, 512, 1024]
LAM_GRID = [0.01, 0.1, 1.0]
MAGIC = 0x314D4C45


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit(X, y, C, H, lam):
    """Random ReLU features + closed-form ridge. Returns (mu, sd, W1, b1, W2, b2)."""
    n, d = X.shape
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0.0] = 1.0
    A = ((X - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = rng.normal(0.0, 1.0 / math.sqrt(d), (d, H)).astype(np.float32)
    b1 = rng.uniform(-0.5, 0.5, H).astype(np.float32)
    Hm = np.maximum(A @ W1 + b1, 0.0)
    Hb = np.concatenate([Hm, np.ones((n, 1), np.float32)], axis=1)
    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    Hf = Hb.astype(np.float64)
    G = Hf.T @ Hf
    G[np.diag_indices_from(G)] += lam
    B = Hf.T @ Y
    Wsol = np.linalg.solve(G, B).astype(np.float32)
    return mu, sd, W1, b1, Wsol[:H], Wsol[H:]


def score(X, y, C, p):
    mu, sd, W1, b1, W2, b2 = p
    A = ((X - mu) / sd).astype(np.float32)
    Hm = np.maximum(A @ W1 + b1, 0.0)
    pred = np.argmax(Hm @ W2 + b2, axis=1)
    return float((pred == y).mean())


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    ntun = n - (4 * n) // 5
    Xfit, yfit, Xtun, ytun = X[: n - ntun], y[: n - ntun], X[n - ntun:], y[n - ntun:]

    best, bH, blam = -1.0, H_GRID[0], LAM_GRID[0]
    for H in H_GRID:
        for lam in LAM_GRID:
            p = fit(Xfit, yfit, C, H, lam)
            s = score(Xtun, ytun, C, p)
            if s > best:
                best, bH, blam = s, H, lam

    mu, sd, W1, b1, W2, b2 = fit(X, y, C, bH, blam)
    d = X.shape[1]
    vals = np.arange(256, dtype=np.float32)[:, None]          # 256 x 1
    T = np.empty((d, 256, bH), np.float32)
    for j in range(d):
        T[j] = ((vals - mu[j]) / sd[j]) * W1[j][None, :]
    out = struct.pack("<4i", MAGIC, d, bH, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-elm inference: ./infer weights.bin in.rec N
 * Random ReLU features via per-byte tables, then a linear readout. Output: one byte per record, argmax class
 * (first max wins). Format: int32 magic 0x314D4C45, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x314D4C45) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || H < 1 || d < 1 ||
        nw != 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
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
            if (a > 0.0f) {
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