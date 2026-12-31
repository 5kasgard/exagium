```hypothesis
Family: label-nystrom — Nyström-approximated RBF kernel ridge classifier for fixed-size byte items.
Why: A full RBF kernel machine is the strongest known model family on this card (krr reached 0.9916 but at 1.6M Ir/item). A Nyström approximation with L=128 landmarks chosen deterministically from the training set keeps the kernel's accuracy (optdigits is nearly convexly separable in RBF space) while cutting inference to one pass over 128 landmarks: ~128 distance loops plus a 128x10 dot, roughly 20-25k Ir/item — below label-gbdt's 41743 at similar or better accuracy. Hyperparameters (gamma, ridge lambda) are chosen on the card's tuning split only, then weights are refit on all of train; a closed-form solve is fully deterministic, so byte-identical retraining is guaranteed.
Falsification: if tuning-split-selected gamma/lambda gives dev accuracy at or below 0.9791, the approximation lost too much of the kernel machine, and the family does not earn its place.
```
```python
"""label-nystrom: Nyström RBF kernel ridge classifier for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, closed-form solve)
Landmarks: L rows of train.in chosen by a seeded permutation. Hyperparameters gamma (RBF width) and
lam (ridge) are picked on the card's tuning split (last 20% of train.in, file order), then refit on all of train.
Weights: int32 magic 0x4E595331 ('NYS1'), d, L, C; float32 gamma, lam; L*d landmark bytes; L*C float32 W.
Score_c = sum_l exp(-gamma * ||x - lm_l||^2) * W[l, c]."""
import json, struct, sys

import numpy as np

L, SEED = 128, 1
GAMMAS = [0.004, 0.008, 0.016, 0.03, 0.06, 0.12]
LAMREL = [1e-5, 1e-4, 1e-3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X, lm, gamma):
    d2 = ((X.astype(np.float32)[:, None, :] - lm.astype(np.float32)[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-gamma * d2)


def fit(K, Y, n, lam):
    A = K.T @ K + (lam * n) * np.eye(K.shape[1])
    return np.linalg.solve(A, K.T @ Y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    rng = np.random.default_rng(SEED)
    lm = X[rng.permutation(n)[:L]]
    ntu = n - n // 5  # tuning split: last 20% in file order
    Xt, yt, Xv, yv = X[:ntu], y[:ntu], X[ntu:], y[ntu:]
    best = (-1.0, None, None)
    for gamma in GAMMAS:
        Kt = feats(Xt, lm, gamma)
        Kv = feats(Xv, lm, gamma)
        for rel in LAMREL:
            w = fit(Kt, Y[:ntu], ntu, rel)
            acc = float(((Kv @ w).argmax(axis=1) == yv).mean())
            if acc > best[0]:
                best = (acc, gamma, rel)
    _, gamma, rel = best
    K = feats(X, lm, gamma)
    w = fit(K, Y, n, rel).astype(np.float32)
    out = struct.pack("<4i2f", 0x4E595331, d, L, C, gamma, rel)
    out += lm.astype(np.uint8).tobytes()
    out += w.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-nystrom: ./infer weights.bin in.rec N
 * Reads N input records (d bytes each), writes exactly N one-byte class outputs.
 * Weights (see train.py): 24-byte header, L*d landmark bytes, L*C float32 weights. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 24 || memcmp(w, "NYS1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, L, C;
    float gamma, lam;
    memcpy(&d, w + 4, 4); memcpy(&L, w + 8, 4); memcpy(&C, w + 12, 4);
    memcpy(&gamma, w + 16, 4); memcpy(&lam, w + 20, 4);
    if (d < 1 || L < 1 || C < 1 || C > 256 || gamma <= 0.0f ||
        nw != 24L + (long)d * L + 4L * L * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *lm = w + 24;
    const float *Wt = (const float *)(lm + (long)d * L);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *ker = malloc(sizeof(float) * L);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int l = 0; l < L; l++) {
            const unsigned char *m = lm + (long)l * d;
            long d2 = 0;
            for (int j = 0; j < d; j++) { int t = (int)xi[j] - (int)m[j]; d2 += t * t; }
            ker[l] = expf(-gamma * (float)d2);
        }
        for (int c = 0; c < C; c++) {
            float s = 0.0f;
            for (int l = 0; l < L; l++) s += ker[l] * Wt[(long)l * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```