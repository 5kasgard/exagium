```hypothesis
Family: label-quad-mn — multinomial (softmax) logistic regression on a feature-selected quadratic expansion of the
z-scaled pixels. Inputs are 8x8 ordinal counts, so digit classes are close to linearly separable after pairwise
products (polynomial kernels historically reach ~0.99 here), and quadratic features give smoother, better-calibrated
boundaries than boosted stumps. Cost is controlled by selecting the top-K cross features with a deterministic
Fisher score on the fit part, choosing K among {0,128,256,512,1024,2080} on the card's tuning split only, then
retraining on all of train. Inference is K*10 + 64*10 multiply-adds: with K=512 that is ~6k MACs, well under
gbdt's 41.7k Ir/item, at hopefully ~0.99 dev accuracy. Failure signature: if tuning accuracy saturates only at
K=2080 and still lands below 0.9791, the quadratic model underfits vs trees and the family fails its goal.
```

```python
"""label-quad-mn: feature-selected quadratic softmax regression for fixed-size ordinal byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features: pixel/16 (linear part) plus pixel_i/16 * pixel_j/16 for i<=j. The K best cross features are ranked by a
Fisher score on the fit part (train minus the last 20%); K is chosen on the tuning split (last 20% of train.in,
file order) from {0,128,256,512,1024,2080}, then the final model is retrained on all of train with that K.
Training: softmax regression, Adam lr 1e-2, L2 1e-4, minibatch 128, fixed seed, single thread.
Weights: int32 magic 0x31514C51, d, C, K; int32 I[K], J[K]; float32 Wlin[d][C], Wq[K][C], b[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, struct, sys

import numpy as np

SEED, LR, L2, BATCH = 1, 1e-2, 1e-4, 128
D = 64
I_TR, J_TR = np.triu_indices(D, 0)
KS = [0, 128, 256, 512, 1024, 2080]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X01, sel):
    """X01: (n,64) float32 pixels/16. sel: index array into cross features, or None."""
    L = X01
    Q = X01[:, I_TR] * X01[:, J_TR]
    if sel is None:
        return np.concatenate([L, Q], axis=1)
    return np.concatenate([L, Q[:, sel]], axis=1)


def fisher_rank(F, y, C):
    """Deterministic ranking of cross features: sum_c |mean(f|c) - mean(f)|, standardized."""
    mu = F.mean(axis=0)
    sd = F.std(axis=0); sd[sd == 0] = 1.0
    Fs = (F - mu) / sd
    score = np.zeros(F.shape[1])
    for c in range(C):
        m = Fs[y == c].mean(axis=0)
        score += np.abs(m - Fs.mean(axis=0))
    return np.argsort(-score, kind="stable")


def train_softmax(F, y, C, epochs, rng):
    n, k = F.shape
    W = np.zeros((k, C), np.float64)
    b = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = F[idx].astype(np.float64), y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            gW = z.T @ P / len(yy) + L2 * W
            gb = P.sum(axis=0) / len(yy)
            t += 1
            c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
            mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            W -= LR * (mW / c1) / (np.sqrt(vW / c2) + 1e-8)
            b -= LR * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)
    return W.astype(np.float32), b.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    X01 = (X.astype(np.float32) / 16.0)

    # tuning split: last 20% of train.in in file order
    n_fit = n - n // 5
    Xfit, yfit = X01[:n_fit], y[:n_fit]
    Xtun, ytun = X01[n_fit:], y[n_fit:]
    Qfit = Xfit[:, I_TR] * Xfit[:, J_TR]
    Qtun = Xtun[:, I_TR] * Xtun[:, J_TR]
    order = fisher_rank(Qfit, yfit, C)
    rng = np.random.default_rng(SEED)

    best_k, best_acc = 0, -1.0
    for K in KS:
        sel = order[:K] if K else None
        Ffit = feats(Xfit, sel)
        Ftun = feats(Xtun, sel)
        ep = min(100, int(np.ceil(300000 / n_fit)))
        W, b = train_softmax(Ffit, yfit, C, ep, np.random.default_rng(SEED + 7))
        acc = float((Ftun.argmax(1) == ytun).mean())
        if acc > best_acc:
            best_k, best_acc = K, acc

    sel = order[:best_k] if best_k else None
    Fall = feats(X01, sel)
    ep = min(300, int(np.ceil(800000 / n)))
    W, b = train_softmax(Fall, y, C, ep, np.random.default_rng(SEED + 13))
    Wlin = W[:D]
    Wq = W[D:]

    out = struct.pack("<4i", 0x31514C51, D, C, best_k)
    if best_k:
        out += I_TR[sel].astype("<i4").tobytes() + J_TR[sel].astype("<i4").tobytes()
    out += Wlin.astype("<f4").tobytes()
    if best_k:
        out += Wq.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-quad-mn inference: ./infer weights.bin in.rec N
 * Weight format: int32 magic 0x31514C51, d, C, K; int32 I[K], J[K];
 * float32 Wlin[d][C], Wq[K][C], b[C]. Pixels are scaled by 1/16, then
 * score_c = b_c + sum_i Wlin[i][c]*x_i + sum_q Wq[q][c]*x_{I[q]}*x_{J[q]}. Output: one byte per record. */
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
    if (nw < 16 || memcmp(wb, "\x51\x4c\x51\x31", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, C, K;
    memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&K, wb + 12, 4);
    if (d < 1 || d > 65536 || C < 1 || C > 256 || K < 0 || K > (int32_t)((long)d * (d + 1) / 2)) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expect = 16 + 8L * K + 4L * ((long)d * C + (long)K * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const int32_t *Iq = (const int32_t *)(wb + 16), *Jq = Iq + K;
    const float *Wlin = (const float *)(Jq + K), *Wq = Wlin + (long)d * C, *b = Wq + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[65536];
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xf[j] = xi[j] * (1.0f / 16.0f);
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int j = 0; j < d; j++)
            for (int c = 0; c < C; c++) acc[c] += Wlin[(long)j * C + c] * xf[j];
        for (int q = 0; q < K; q++) {
            float p = xf[Iq[q]] * xf[Jq[q]];
            const float *w = Wq + (long)q * C;
            for (int c = 0; c < C; c++) acc[c] += w[c] * p;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```