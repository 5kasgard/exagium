```hypothesis
Family: label-distill2l — ensemble self-distillation. Train 7 diverse one-hidden-layer teachers
(each sees a random 75% bag of pixels, plus deterministic 8x8 shift augmentation), average their
probabilities, then distill (soft targets + hard labels) into one compact student with two hidden
layers (H1=128, H2=64). Export folds the first layer into per-byte lookup tables, so inference is
64 table adds + 128x64 + 64x10 MACs (~15-20k Ir/item), roughly half of label-gbdt's 41743.
Why well here: optdigits digits are shift-sensitive, so augmentation + pixel bagging gives an
ensemble well above a single MLP; distillation keeps most of the ensemble's accuracy in one
small deterministic model. Success = dev accuracy >= 0.979 (gbdt) at lower Ir/item, or within
~0.5% of it at well under half the cost. Failure = student lands nearer label-linear (0.961),
showing the additive-table first layer throws away the ensemble's accuracy.
```
```python
"""Ensemble self-distillation (label-distill2l) for label tasks with fixed-size byte items.
Teachers: 7 one-hidden-layer MLPs, each trained on a deterministic 75% pixel bag over 9 shifted
copies of every training record (8x8 images, shifts in {-1,0,1}^2). Their averaged probabilities
plus the hard labels become soft targets for a two-hidden-layer student (H1=128, H2=64). The
student's first layer is folded into per-byte lookup tables at export.
Weights: int32 magic 0x444C5331, d, H1, H2, C; float32 T[d][256][H1], b1[H1], W2[H1][H2], b2[H2],
W3[H2][C], b3[C].
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, single thread)"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

MAGIC = 0x444C5331
N_TEACHERS, TH, KEEP = 7, 64, 0.75
TE_EPOCHS, ST_EPOCHS, BATCH, LR, L2 = 40, 60, 128, 3e-3, 1e-5
H1, H2 = 128, 64
SHIFTS = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def shift_img(v, dx, dy):
    out = np.zeros(64, np.uint8)
    for r in range(8):
        rr = r + dy
        if rr < 0 or rr > 7:
            continue
        for c in range(8):
            cc = c + dx
            if 0 <= cc <= 7:
                out[rr * 8 + cc] = v[r * 8 + c]
    return out


def adam_step(params, grads, state, t):
    for i, (p, gr) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * gr
        v *= 0.999; v += 0.001 * gr * gr
        p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)


def train_teacher(Xf, y, C, seed):
    rng = np.random.default_rng(seed)
    n, k = Xf.shape
    mask = rng.random(k) < KEEP
    while mask.sum() < max(8, k // 3):
        mask[rng.integers(k)] = True
    Xm = Xf * mask[None, :].astype(np.float32)
    W1 = (rng.uniform(-1, 1, (k, TH)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(TH, np.float32)
    W2 = (rng.uniform(-1, 1, (TH, C)) * math.sqrt(6.0 / TH)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(TE_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Xm[idx], y[idx]
            a = z @ W1 + b1; h = np.maximum(a, 0)
            S = h @ W2 + b2; S -= S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            adam_step(params, grads, state, t)
    return params, mask


def teacher_probs(params, mask, Xf):
    W1, b1, W2, b2 = params
    z = Xf * mask[None, :].astype(np.float32)
    h = np.maximum(z @ W1 + b1, 0)
    S = h @ W2 + b2; S -= S.max(axis=1, keepdims=True)
    P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
    return P


def train_student(Xf, Q, C):
    rng = np.random.default_rng(1000 + N_TEACHERS)
    n, k = Xf.shape
    W1 = (rng.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(ST_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, q = Xf[idx], Q[idx]
            a1 = z @ W1 + b1; h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2; h2 = np.maximum(a2, 0)
            S = h2 @ W3 + b3; S -= S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            dS = ((P - q) / len(idx)).astype(np.float32)
            dh2 = dS @ W3.T; da2 = dh2 * (a2 > 0)
            dh1 = da2 @ W2.T; da1 = dh1 * (a1 > 0)
            grads = [z.T @ da1 + L2 * W1, da1.sum(0),
                     h1.T @ da2 + L2 * W2, da2.sum(0),
                     h2.T @ dS + L2 * W3, dS.sum(0)]
            t += 1
            adam_step(params, grads, state, t)
    return params


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0); sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)
    Xa = np.concatenate([np.stack([shift_img(row, dx, dy) for row in X]) for dx, dy in SHIFTS])
    ya = np.tile(y, len(SHIFTS))
    Xaf = ((Xa - mu) / sd).astype(np.float32)
    Pens = np.zeros((len(Xa), C), np.float64)
    for ti in range(1, N_TEACHERS + 1):
        params, mask = train_teacher(Xaf, ya, C, ti)
        Pens += teacher_probs(params, mask, Xaf)
    Pens /= N_TEACHERS
    onehot = np.zeros((len(Xa), C), np.float32)
    onehot[np.arange(len(Xa)), ya] = 1.0
    Q = (0.7 * Pens + 0.3 * onehot).astype(np.float32)
    W1, b1, W2, b2, W3, b3 = train_student(Xaf, Q, C)
    vals = np.arange(256, dtype=np.float64)[:, None]
    T = np.empty((d, 256, H1), np.float32)
    for j in range(d):
        E = ((vals - mu[j]) / sd[j]).astype(np.float32)
        T[j] = E @ W1[j:j + 1]
    out = struct.pack("<5i", MAGIC, d, H1, H2, C)
    out += np.ascontiguousarray(T).astype("<f4").tobytes()
    for p in (b1, W2, b2, W3, b3):
        out += np.ascontiguousarray(p).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-distill2l inference: ./infer weights.bin in.rec N
 * Two-hidden-layer student with per-byte table first layer. Output: one byte per item, argmax
 * class (first max wins). Format: int32 magic 0x444C5331, d, H1, H2, C; float32 T[d][256][H1],
 * b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]. */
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
    if (nw < 20 || hd[0] != 0x444C5331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (d < 1 || d > 65536 || H1 < 1 || H1 > 65536 || H2 < 1 || H2 > 65536 ||
        C < 1 || C > 256 ||
        nw != 20 + 4L * ((long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H1);
    float *s2 = malloc(sizeof(float) * H2);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int u = 0; u < H1; u++) acc[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) acc[u] += t[u];
        }
        for (int v = 0; v < H2; v++) s2[v] = b2[v];
        for (int u = 0; u < H1; u++) {
            float h = acc[u] > 0.0f ? acc[u] : 0.0f;
            if (h == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) s2[v] += h * w[v];
        }
        for (int c = 0; c < C; c++) sc[c] = b3[c];
        for (int v = 0; v < H2; v++) {
            float h = s2[v] > 0.0f ? s2[v] : 0.0f;
            if (h == 0.0f) continue;
            const float *w = W3 + (long)v * C;
            for (int c = 0; c < C; c++) sc[c] += h * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```