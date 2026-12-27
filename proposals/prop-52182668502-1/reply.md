```hypothesis
Family: label-elm — an extreme learning machine: a fixed random tanh feature layer (seeded, no learning) plus a closed-form ridge-regression readout, one-vs-all on the 10 digits.
Why here: optdigits is small (2867×64) and nearly linearly separable after a nonlinear random embedding; a 1500-unit tanh random layer with L2-tuned ridge typically reaches 0.97–0.99, i.e. gbdt/MLP territory, while training is one linear solve (fast, deterministic, exact — no epochs, no SGD variance).
Inference is the same table shape as the existing families (per-pixel-value feature weights, then one hidden layer), so cost should be near label-mlp16 (~8.7k Ir/item), far below gbdt.
Regularization strength is chosen on the card's tuning split (last 20% of train.in, file order) and the final model is retrained on all of train, per the contract.
What would show it does not work: dev accuracy at or below label-gbdt's 0.9791 (random features not expressive enough for the 17-level count pixels), or lambda sensitivity so sharp that no fixed grid finds a good spot.
```
```python
"""label-elm: extreme learning machine for label tasks with fixed-size byte items.
Fixed random tanh features (seed 1) + closed-form ridge readout; ridge lambda chosen on the
card's tuning split (last 20% of train.in, file order), then refit on all of train.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, single thread)
Weights format: int32 magic 0x454C4D31, d, L (value levels), F (features), C (classes);
float32 T[d][L][F] (per-byte feature table), float32 W[F][C], float32 b[C]."""
import json, struct, sys

import numpy as np

SEED, F, L = 1, 1500, 32
LAMBDAS = [1e-2, 1e-1, 1.0, 10.0]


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, d).astype(np.float64) / 16.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)
    R = rng.normal(0.0, 1.0 / np.sqrt(d), (d, F))

    def hidden(Xc):
        return np.tanh(Xc @ R)

    def fit(Hc, Y, lam):
        A = Hc.T @ Hc + lam * np.eye(Hc.shape[1])
        return np.linalg.solve(A, Hc.T @ Y)

    Y = np.eye(C)[y]
    ntr = n - n // 5  # tuning split: last 20% in file order
    Htr, Hva = hidden(X[:ntr]), hidden(X[ntr:])
    best_acc, best_lam = -1.0, LAMBDAS[0]
    for lam in LAMBDAS:
        W = fit(Htr, Y[:ntr], lam)
        acc = float((np.argmax(Hva @ W, axis=1) == y[ntr:]).mean())
        print("lambda %g tuning acc %.4f" % (lam, acc), file=sys.stderr)
        if acc > best_acc:
            best_acc, best_lam = acc, lam
    H = np.concatenate([hidden(X), np.ones((n, 1))], axis=1)
    Wall = fit(H, Y, best_lam)
    W, b = Wall[:F], Wall[F]
    tr_acc = float((np.argmax(H @ Wall, axis=1) == y).mean())
    print("lambda %g full-train acc %.4f" % (best_lam, tr_acc), file=sys.stderr)

    T = np.zeros((d, L, F), dtype=np.float64)
    for j in range(d):
        T[j] = R[j][None, :] / 16.0  # sum_j v_j * T[j][v][f] == (X/16 @ R)[f]
    out = struct.pack("<5i", 0x454C4D31, d, L, F, C)
    out += T.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-elm inference: ./infer weights.bin in.rec N
 * h_f = tanh(sum_j x_j * T[j][x_j][f]); class = argmax_c (b_c + sum_f h_f W[f][c]), first max wins.
 * Format (train.py): int32 magic 0x454C4D31, d, L, F, C; float32 T[d][L][F], W[F][C], b[C]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454C4D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], L = hd[2], F = hd[3], C = hd[4];
    if (d < 1 || L < 1 || L > 256 || F < 1 || C < 1 || C > 256 ||
        nw != 20 + 4L * ((long)d * L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 5), *W = T + (long)d * L * F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * F), *h = malloc(sizeof(float) * F), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int f = 0; f < F; f++) acc[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            int v = xi[j] < L ? xi[j] : L - 1;
            const float *t = T + ((long)j * L + v) * F;
            for (int f = 0; f < F; f++) acc[f] += t[f];
        }
        for (int f = 0; f < F; f++) h[f] = tanhf(acc[f]);
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int f = 0; f < F; f++) {
            float hf = h[f];
            const float *w = W + (long)f * C;
            for (int c = 0; c < C; c++) s[c] += hf * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```