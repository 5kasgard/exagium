```hypothesis
Family: label-quad2 — a quadratic softmax classifier over sparse adjacent-pair products.
Features: 64 centered pixel values plus x_i*x_j for all 210 pixel pairs that are
8-neighbours on the 8x8 grid (capture strokes/joints, like the "poly" hint: 0.9895)
but with 274 features instead of 2144, so inference is one 274x10 dot product.
Why it should do well here: digit confusion in optdigits is mostly about local
shape conjunctions (loops vs gaps), which second-order terms on adjacent pixels
model directly; training is convex softmax with Adam, deterministic, seconds fast.
Expected: accuracy >= label-mlp16 (~0.977-0.985) at ~7-9k Ir/item, i.e. gbdt-level
accuracy at 5x lower cost. Falsified if accuracy lands near label-linear (0.9613),
meaning adjacent-pair products add nothing over z-scored linear terms.
```

```python
"""Adjacent-pair quadratic softmax (label-quad2) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features: z-scored bytes plus products x_i*x_j for pixel pairs adjacent on the
sqrt(d) x sqrt(d) grid (8-neighbourhood). Multinomial logistic regression, Adam
lr 3e-3, minibatch 64, L2 tuned on the card's tuning split (last 20% of train.in,
file order), then retrained on all of train. Deterministic.
Weights format: int32 magic 0x51534C31, d, P, C; float32 mu[d]; uint16 pairs[2P];
float32 W[(d+P)*C] feature-major; float32 b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, BATCH, MAX_EPOCHS, SAMPLES = 1, 3e-3, 64, 200, 900000
L2_GRID = [1e-4, 3e-4, 1e-3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_pairs(d):
    r = int(round(math.sqrt(d)))
    pairs = []
    for i in range(d):
        ri, ci = divmod(i, r)
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            nr, nc = ri + dr, ci + dc
            if 0 <= nr < r and 0 <= nc < r:
                pairs.append((i, nr * r + nc))
    return pairs


def feats(X, mu, pairs):
    Xc = X.astype(np.float64) - mu
    if pairs:
        pr = np.stack([Xc[:, i] * Xc[:, j] for i, j in pairs], axis=1)
        return np.concatenate([Xc, pr], axis=1)
    return Xc


def train_softmax(Z, y, C, l2):
    n, k = Z.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    rng = np.random.default_rng(SEED)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + l2 * W
            gb = g.sum(0)
            t += 1
            c09, c099 = 1 - 0.9 ** t, 1 - 0.999 ** t
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / c09) / (np.sqrt(vW / c099) + 1e-8)
            b -= LR * (mb / c09) / (np.sqrt(vb / c099) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    d, C = card["input"]["bytes"], card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    pairs = make_pairs(d)
    mu = X.astype(np.float64).mean(0)
    n80 = n - n // 5  # tuning split: last 20% in file order
    best_acc, best_l2 = -1.0, L2_GRID[0]
    for l2 in L2_GRID:
        W, b = train_softmax(feats(X[:n80], mu, pairs), y[:n80], C, l2)
        pred = (feats(X[n80:], mu, pairs) @ W + b).argmax(1)
        acc = float((pred == y[n80:]).mean())
        if acc > best_acc:
            best_acc, best_l2 = acc, l2
    W, b = train_softmax(feats(X, mu, pairs), y, C, best_l2)
    out = struct.pack("<4i", 0x51534C31, d, len(pairs), C)
    out += mu.astype("<f4").tobytes()
    out += np.array([p for pr in pairs for p in pr], dtype="<u2").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Adjacent-pair quadratic softmax (label-quad2): ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x51534C31, d, P, C; float32 mu[d]; uint16 pairs[2P];
 * float32 W[(d+P)*C] feature-major; float32 b[C]. Features: centered bytes and
 * products x_i*x_j over the stored adjacent pairs. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, P, C;
    memcpy(&d, wb, 4); memcpy(&P, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (d < 1 || d > 4096 || P < 0 || P > 65535 || C < 1 || C > 256 ||
        nw != 16 + 4L * d + 4L * P + 4L * ((long)d + P) * C + 4L * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const uint16_t *pr = (const uint16_t *)(wb + 16 + 4L * d);
    const float *W = (const float *)(wb + 16 + 4L * d + 4L * P);
    const float *b2 = W + ((long)d + P) * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long F = d + P;
    float *feat = malloc(sizeof(float) * F);
    float *s = malloc(sizeof(float) * C);
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) feat[j] = (float)xi[j] - mu[j];
        for (int p = 0; p < P; p++)
            feat[d + p] = feat[pr[2 * p]] * feat[pr[2 * p + 1]];
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (long f = 0; f < F; f++) {
            float v = feat[f];
            const float *wf = W + f * C;
            for (int c = 0; c < C; c++) s[c] += v * wf[c];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```