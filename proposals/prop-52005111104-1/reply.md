```hypothesis
Family: label-rff — Random Fourier Features (Rahimi & Recht 2007) + multinomial logistic regression.
Z = sqrt(2/D)*cos(W x + b) with W ~ N(0, 1/sigma^2) approximates an RBF kernel; linear logistic on Z
is close to kernel-SVM/krr accuracy (best ever here: 0.9916) at a fraction of its inference cost.
optdigits is small (2867 train) and low-dim (64), so D=128..256 features suffice; inference is one
64-length dot product per feature plus one cosine-table lookup, ~15-20k Ir/item — well under gbdt's
41743 while hopefully beating 0.9791. Cosines are pre-quantized into an 8192-entry table baked into
the weights, so infer.c needs no libm transcendentals. (D, sigma, L2) are chosen on the tuning split
(last 20% of train.in), then retrained on all of train, exactly as the card requires.
Falsification: if tuning-split-selected RFF logistic lands below gbdt's 0.9791 on dev, or above it
only at more than gbdt's Ir/item, the family does not pay for itself here.
```
```python
"""label-rff: Random Fourier Features + multinomial logistic regression for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features Z = sqrt(2/D) * cos(W x + b), W ~ N(0, 1/sigma^2): an RBF-kernel approximation. Multinomial
logistic regression on Z by Adam. (D, sigma, l2) tuned on the card's tuning split (last 20% of
train.in, file order), then refit on all of train. Weights file (all little-endian):
int32 magic 0x52464631, d, D, C, L; float32 mu[d], inv_sd[d], Ws[D*d] (pre-scaled by 1/sd),
badj[D] (b - Ws.mu), cos_table[L] (cos(2*pi*(i+0.5)/L)), W2[D*C], b2[C] (absorbing sqrt(2/D))."""
import json, math, struct, sys

import numpy as np

SEED, L, LR, BATCH, SAMPLES, MAX_EPOCHS = 1, 8192, 0.05, 64, 400000, 300
GRID = [(D, sg, l2) for D in (128, 256) for sg in (4.0, 8.0, 16.0) for l2 in (1e-4, 1e-3, 1e-2)]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_feats(X, W, b):
    return (np.cos(X @ W.T + b[None, :]) * math.sqrt(2.0 / W.shape[0])).astype(np.float32)


def fit_logistic(Z, y, C, l2, seed):
    rng = np.random.default_rng(seed)
    n, D = Z.shape
    W2 = np.zeros((D, C), np.float32)
    b2 = np.zeros(C, np.float32)
    m = np.zeros_like(W2); v = np.zeros_like(W2); mb = np.zeros_like(b2); vb = np.zeros_like(b2)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gw = z.T @ g + l2 * W2
            gb = g.sum(0)
            t += 1
            c1 = 1 - 0.9 ** t; c2 = 1 - 0.999 ** t
            m *= 0.9; m += 0.1 * gw; v *= 0.999; v += 0.001 * gw * gw
            W2 -= LR * (m / c1) / (np.sqrt(v / c2) + 1e-8)
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            b2 -= LR * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)
    return W2, b2


def accuracy(W, b, W2, b2, X, y):
    if len(X) == 0:
        return 0.0
    Z = make_feats(X, W, b)
    return float((Z @ W2 + b2).argmax(1) == y).mean() if False else float(np.mean((Z @ W2 + b2).argmax(1) == y))


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    nt = n - n // 5  # tuning split = last 20% in file order
    Xa, ya, Xt, yt = X[:nt], y[:nt], X[nt:], y[nt:]

    best, best_cfg = -1.0, None
    for gi, (D, sg, l2) in enumerate(GRID):
        rng = np.random.default_rng(SEED * 1000 + gi)
        W = (rng.normal(0.0, 1.0 / sg, (D, d)) ).astype(np.float32)
        b = rng.uniform(0.0, 2.0 * np.pi, D).astype(np.float32)
        Za = make_feats(Xa, W, b)
        W2, b2 = fit_logistic(Za, ya, C, l2, SEED)
        acc = accuracy(W, b, W2, b2, Xt, yt)
        if acc > best + 1e-12:
            best, best_cfg = acc, (D, sg, l2, gi)
    D, sg, l2, gi = best_cfg

    # refit on all of train with the chosen settings
    rng = np.random.default_rng(SEED * 1000 + gi)
    W = (rng.normal(0.0, 1.0 / sg, (D, d))).astype(np.float32)
    b = rng.uniform(0.0, 2.0 * np.pi, D).astype(np.float32)
    Z = make_feats(X, W, b)
    W2, b2 = fit_logistic(Z, y, C, l2, SEED)

    mu = X.mean(0)
    sd = X.std(0); sd[sd == 0] = 1.0
    Ws = (W / sd[None, :]).astype(np.float32)
    badj = (b - Ws @ mu).astype(np.float32)
    scale = math.sqrt(2.0 / D)
    W2 = (W2 * scale).astype(np.float32)
    b2 = (b2 * scale).astype(np.float32)
    table = np.cos(2.0 * np.pi * (np.arange(L) + 0.5) / L).astype(np.float32)

    out = struct.pack("<5i", 0x52464631, d, D, C, L)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += Ws.astype("<f4").tobytes() + badj.astype("<f4").tobytes()
    out += table.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Weight format (see train.py): header 5 x int32 (magic 0x52464631, d, D, C, L), then float32 arrays
 * mu[d], inv_sd[d], Ws[D*d], badj[D], cos_table[L], W2[D*C], b2[C].
 * Per item: t_j = badj[j] + sum_i x_i * Ws[j*d+i]; z_j = table[index of (t_j mod 2*pi)];
 * score_c = b2[c] + sum_j z_j * W2[j*C+c]; output argmax class (first max wins), one byte. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    if (nw < 20 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = hd[1], D = hd[2], C = hd[3], L = hd[4];
    if (d < 1 || d > 65536 || D < 1 || D > 65536 || C < 1 || C > 256 ||
        (L & (L - 1)) != 0 || L < 2 ||
        nw != 20 + 4L * (2L * d + 2L * D + L + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 5);
    const float *invsd = mu + d;
    const float *Ws = invsd + d;
    const float *badj = Ws + (long)d * D;
    const float *table = badj + D;
    const float *W2 = table + L;
    const float *b2 = W2 + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *t = malloc(sizeof(float) * D);
    float *s = malloc(sizeof(float) * C);
    if (!t || !s) { fprintf(stderr, "oom\n"); return 3; }
    const float INV2PI = (float)(1.0 / (2.0 * M_PI));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < D; j++) {
            const float *w = Ws + (long)j * d;
            float acc = badj[j];
            for (int p = 0; p < d; p++) acc += (float)xi[p] * w[p];
            t[j] = acc;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int j = 0; j < D; j++) {
            float ph = t[j] * INV2PI;
            ph -= floorf(ph);                 /* phase in [0,1) */
            int idx = (int)(ph * L) & (L - 1);
            float z = table[idx];
            const float *wj = W2 + (long)j * C;
            for (int c = 0; c < C; c++) s[c] += z * wj[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```