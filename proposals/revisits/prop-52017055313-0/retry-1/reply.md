```hypothesis
Family: rff-ridge — one-vs-all ridge regression on random Fourier features (Rahimi & Recht 2007), approximating an RBF kernel over the 64 scaled pixel counts.
Why: exact kernel ridge on optdigits scored 0.9916 in past proposals, so the kernel shape fits this data; RFF keeps the kernel's accuracy while making both training (closed-form ridge, deterministic, seconds) and inference cheap (D cosines + a D*C dot), unlike the 1.6M Ir/item exact-KRR. Tuning gamma and lambda only on the card's tuning split.
Expected: accuracy ~0.985-0.99 at ~30-60k Ir/item, beating label-gbdt (0.9791) or matching it far below 41743 Ir/item... at D=256 we aim to beat it on accuracy.
Falsified if: tuning-split accuracy stays below ~0.975 after the gamma grid, meaning the RFF approximation (D=256) is too coarse — then the family does not beat gbdt.
```

```python
"""rff-ridge: one-vs-all ridge regression on random Fourier features for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single process)
Features: x/16 (optdigits counts 0..16), z_j = sqrt(2/D)*cos(gamma^0.5 w_j . x + b_j), plus a constant 1.
gamma and lambda tuned on the last 20% of train.in (file order), then refit on all of train.
Weights: int32 magic 0x52464631, d, D, C; float32 scale, Wf[d*D], b[D], A[(D+1)*C] (row D is the bias row)."""
import json, math, struct, sys

import numpy as np

SEED, D = 1, 256
GAMMAS = [0.03, 0.1, 0.3, 1.0, 3.0]
LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X, Wf, b, scale):
    Z = np.cos(X @ Wf + b) * scale
    return np.concatenate([Z, np.ones((Z.shape[0], 1), np.float64)], axis=1)


def fit(Z, Y, lam):
    k = Z.shape[1]
    G = Z.T @ Z + lam * np.eye(k)
    return np.linalg.solve(G, Z.T @ Y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64) / 16.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    n_tune = n - n * 4 // 5  # last 20% of train.in in file order
    Xtr, ytr = X[:n - n_tune], y[:n - n_tune]
    Xt, yt = X[n - n_tune:], y[n - n_tune:]
    Y_all = np.zeros((n, C))
    Y_all[np.arange(n), y] = 1.0
    scale = math.sqrt(2.0 / D)

    best = None
    for gamma in GAMMAS:
        rng = np.random.default_rng(SEED)
        Wf = rng.normal(0.0, math.sqrt(gamma), (d, D))
        b = rng.uniform(0.0, 2.0 * math.pi, D)
        Ztr = feats(Xtr, Wf, b, scale)
        Zt = feats(Xt, Wf, b, scale)
        for lam in LAMBDAS:
            A = fit(Ztr, Y_all[:n - n_tune], lam)
            pred = np.argmax(Zt @ A, axis=1)
            acc = float((pred == yt).mean())
            if best is None or acc > best[0]:
                best = (acc, gamma, lam)

    acc, gamma, lam = best
    rng = np.random.default_rng(SEED)
    Wf = rng.normal(0.0, math.sqrt(gamma), (d, D))
    b = rng.uniform(0.0, 2.0 * math.pi, D)
    Z = feats(X, Wf, b, scale)
    A = fit(Z, Y_all, lam)

    out = struct.pack("<4i", 0x52464631, d, D, C)
    out += struct.pack("<f", scale)
    out += Wf.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += A.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* rff-ridge inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x52464631, d, D, C; float32 scale; float32 Wf[d*D], b[D], A[(D+1)*C].
 * Per item: z_j = scale*cos(dot(x,Wf_j)+b_j) for j<D, z_D=1; class scores = A^T z; argmax, first max wins.
 * Output record: 4-byte little-endian length (1), then the class byte. */
#include <math.h>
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "RFF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, D, C;
    memcpy(&d, wb + 4, 4); memcpy(&D, wb + 8, 4); memcpy(&C, wb + 12, 4);
    float scale;
    memcpy(&scale, wb + 16, 4);
    long extras = (long)d * D + D + (long)(D + 1) * C;
    if (d < 1 || D < 1 || C < 1 || C > 256 || nw != 20 + 4L * extras) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *Wf = (const float *)(wb + 20);
    const float *b = Wf + (long)d * D;
    const float *A = b + D;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * (D + 1));
    float *s = malloc(sizeof(float) * C);
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < D; j++) {
            float dot = 0.0f;
            const float *w = Wf + (long)j * d;
            for (int t = 0; t < d; t++) dot += w[t] * (float)xi[t];
            z[j] = scale * cosf(dot + b[j]);
        }
        z[D] = 1.0f;
        for (int c = 0; c < C; c++) {
            float sc = 0.0f;
            const float *a = A + (long)c * (D + 1);
            for (int j = 0; j <= D; j++) sc += a[j] * z[j];
            s[c] = sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        out1 = best;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out1, 1, 1, stdout);
    }
    return 0;
}
```