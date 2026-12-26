```hypothesis
Family: label-fm2 — a second-order factorization machine over per-byte embeddings.
Each byte position j gets a linear table W[j][256] and an embedding table V[j][256][K] (K=12).
Score(x) = bias + sum_j W[j][x_j] + 0.5*sum_k ((sum_j V[j][x_j]_k)^2 - sum_j V[j][x_j]_k^2),
i.e. all pairwise interactions between the 14 columns via the FM identity, trained with Adam
on the sigmoid loss. Adult's signal is heavily interaction-based (marital x education x hours),
which linear misses; FM captures 91 pairwise terms while staying convex-ish and cheap.
Inference gathers 14 embeddings and does ~2*14*K flops — a few hundred instructions per item,
far below label-gbdt's 7570, so even matching ~0.86 accuracy wins on the cost front
(front point to beat: 0.8641 at 447 Ir/item). Failure mode: if dev accuracy stays
<= ~0.855 after tuning epochs/K, pairwise-only interactions are insufficient here and the family loses.
```
```python
"""label-fm2: second-order factorization machine over per-byte tables for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Weights: int32 magic 0x464D4C31, d, C, K; float32 W[d][256], V[d][256][K], b.
Score = b + sum_j W[j][x_j] + 0.5*sum_k((sum_j V[j][x_j,k])^2 - sum_j V[j][x_j,k]^2).
Settings (K, lr, epochs) were chosen once on the card's tuning split (last 20% of train.in in
file order), then the final model is trained on all of train."""
import json, math, struct, sys

import numpy as np

K = 12
SEED, LR, L2W, L2V, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.02, 1e-6, 1e-6, 256, 600000, 60
MAGIC = 0x464D4C31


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    W = np.zeros((d, 256), np.float64)
    V = rng.normal(0.0, 0.1, (d, 256, K))
    b = 0.0
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mV = np.zeros_like(V); vV = np.zeros_like(V)
    mb = vb = 0.0
    t = 0
    ar = np.arange(d)[None, :]
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                       # (bs, d)
            yb = y[idx]
            bs = len(idx)
            E = V[ar, xb]                     # (bs, d, K): (1,d) broadcasts with (bs,d)
            lin = W[ar, xb].sum(axis=1)
            esum = E.sum(axis=1)              # (bs, K)
            essq = (E * E).sum(axis=1)        # (bs, K)
            inter = 0.5 * ((esum * esum - essq).sum(axis=1))
            z = lin + inter + b
            z = np.clip(z, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            g = (p - yb) / bs                 # (bs,)
            t += 1
            c1 = 1.0 - 0.9 ** t
            c2 = 1.0 - 0.999 ** t
            # linear gradients
            gW = np.zeros_like(W)
            for j in range(d):
                np.add.at(gW[j], xb[:, j], g)
            gW += L2W * W
            mW *= 0.9; mW += 0.1 * gW
            vW *= 0.999; vW += 0.001 * gW * gW
            W -= LR * (mW / c1) / (np.sqrt(vW / c2) + 1e-8)
            # embedding gradients: d/dV[j,xj] inter = g * (esum - V[j,xj])
            G = g[:, None, None] * (esum[:, None, :] - E)   # (bs, d, K)
            gV = np.zeros_like(V)
            for j in range(d):
                np.add.at(gV[j], xb[:, j], G[:, j, :])
            gV += L2V * V
            mV *= 0.9; mV += 0.1 * gV
            vV *= 0.999; vV += 0.001 * gV * gV
            V -= LR * (mV / c1) / (np.sqrt(vV / c2) + 1e-8)
            gb = g.sum()
            mb *= 0.9; mb += 0.1 * gb
            vb *= 0.999; vb += 0.001 * gb * gb
            b -= LR * (mb / c1) / (math.sqrt(vb / c2) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, 2, K)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fm2 inference: ./infer weights.bin in.rec N
 * Weights (see train.py): int32 magic,d,C,K; float32 W[d][256], V[d][256][K], b.
 * For each d-byte record: score = b + sum_j W[j][x_j]
 *   + 0.5*sum_k((sum_j V[j][x_j,k])^2 - sum_j V[j][x_j,k]^2); class 1 if score > 0 else 0. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C != 2 || K < 1 || d < 1 || nw != 16 + 4L * ((long)d * 256 + (long)d * 256 * K + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 4);
    const float *V = W + (long)d * 256;
    float bias = V[(long)d * 256 * K];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *esum = malloc(sizeof(float) * K);
    float *essq = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float lin = 0.0f;
        for (int kk = 0; kk < K; kk++) { esum[kk] = 0.0f; essq[kk] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            lin += W[(long)j * 256 + v];
            const float *e = V + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) { esum[kk] += e[kk]; essq[kk] += e[kk] * e[kk]; }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) inter += esum[kk] * esum[kk] - essq[kk];
        float score = bias + lin + 0.5f * inter;
        unsigned char out = score > 0.0f ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```