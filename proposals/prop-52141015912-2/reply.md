```hypothesis
Family: label-poly2 — degree-2 polynomial logistic regression (bilinear pixel-pair interactions) for fixed-size byte label tasks. Each pair of pixels (j<k) contributes w_jk * x_j * x_k to every class score, plus linear terms. It should do well on optdigits because digits are distinguished by stroke co-occurrences (which pixel pairs are inked together), which a purely linear model misses (0.9613) while trees capture only axis-aligned splits. Historically "poly" reached 0.9895 here, above label-gbdt's 0.9791. Inference is ~2016 pair terms x 10 classes of fused multiply-adds, no branches, so it should land far below krr's 1.6M Ir/item and plausibly near or under gbdt's 41.7k. Failure mode: if quadratic interactions mostly duplicate what linear+regularization already gives (dev accuracy <= 0.9791 or worse than label-linear by <0.01), the family adds nothing.
```
```python
"""label-poly2: degree-2 polynomial logistic regression for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features: linear x_j/8 plus all quadratic products (x_j/8)*(x_k/8) for j<k. Multinomial logistic regression
trained with Adam (lr 5e-2, L2 1e-4, minibatch 64, epochs min(150, ceil(600000/n))), seed fixed.
weights.bin: int32 magic 0x504F4C32, d, C; then float32 Wq[P][C] (P = d(d-1)/2, pair order j=0..d-1, k=j+1..d-1),
float32 Wl[d][C], float32 b[C]."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x504F4C32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 5e-2, 1e-4, 64, 600000, 150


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    assert len(X) == n and n > 0
    js, ks = np.triu_indices(d, 1)
    Xf = X.astype(np.float32) / 8.0
    Z = np.concatenate([Xf, Xf[:, js] * Xf[:, ks]], axis=1)  # (n, d + P)
    kfeat = Z.shape[1]
    rng = np.random.default_rng(SEED)
    W = (rng.normal(0.0, 0.01, (kfeat, C))).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            gW = (z.T @ P / len(yy) + L2 * W).astype(np.float32)
            gb = (P.sum(0) / len(yy)).astype(np.float32)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    Pn = len(js)
    Wq = W[d:].astype("<f4")            # (P, C)
    Wl = W[:d].astype("<f4")            # (d, C)
    out = (struct.pack("<3i", MAGIC, d, C)
           + Wq.tobytes() + Wl.tobytes() + b.astype("<f4").tobytes())
    expected = 12 + 4 * (Pn * C + d * C + C)
    assert len(out) == expected, (len(out), expected)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2: ./infer weights.bin in.rec N
 * Score = b[c] + sum_j (x_j/8)*Wl[j][c] + sum_{j<k} (x_j*x_k/64)*Wq[pair][c]; output argmax (first max wins).
 * weights.bin: int32 magic 0x504F4C32, d, C; float32 Wq[d(d-1)/2][C], Wl[d][C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x504F4C32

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
    int32_t hd[3];
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(hd, wb, 12);
    if (hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long P = (long)d * (d - 1) / 2;
    if (nw != 12 + 4L * (P * (long)C + (long)d * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *Wq = malloc(P * C * sizeof(float));
    float *Wl = malloc((long)d * C * sizeof(float));
    float *bb = malloc(C * sizeof(float));
    if (!Wq || !Wl || !bb) { fprintf(stderr, "oom\n"); return 3; }
    memcpy(Wq, wb + 12, P * C * sizeof(float));
    memcpy(Wl, wb + 12 + P * C * sizeof(float), (long)d * C * sizeof(float));
    memcpy(bb, wb + 12 + (P + (long)d) * C * sizeof(float), C * sizeof(float));
    free(wb);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(C * sizeof(float));
    if (!s) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = bb[c];
        for (int j = 0; j < d; j++) {
            float v = xi[j] * 0.125f;
            const float *w = Wl + (long)j * C;
            for (int c = 0; c < C; c++) s[c] += v * w[c];
        }
        long pp = 0;
        for (int j = 0; j < d; j++) {
            int xj = xi[j];
            for (int k2 = j + 1; k2 < d; k2++, pp++) {
                float p = (float)(xj * xi[k2]) * 0.015625f;
                const float *w = Wq + pp * C;
                for (int c = 0; c < C; c++) s[c] += p * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```