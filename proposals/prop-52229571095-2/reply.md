```hypothesis
Family: label-krr — kernel ridge regression (least-squares classification) with an RBF kernel,
one shared kernel over all classes (multi-output dual solved in closed form with numpy).
Why here: optdigits is small (2867x64, pixels 0..16) and highly cluster-structured; an RBF
kernel classifier is known to reach ~0.98+ on this dataset, above label-gbdt's 0.9791, and the
dual is a single deterministic linear solve (no SGD randomness, byte-identical weights trivially).
gamma and lambda are chosen on the card's tuning split (last 20% of train.in), then re-fit on all
of train. Small dual coefficients are pruned so infer cost stays bounded (~10^5 Ir/item, fine since
we target accuracy, not cost). Failure mode: if tuned dev accuracy <= 0.9791, or the pruned model
loses more than ~0.005 vs unpruned, the family does not beat gbdt and should be dropped.
```

```python
"""label-krr: kernel ridge regression (RBF) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Weights: int32 magic 0x3153534C, int32 nSV, d, C, float32 gamma;
then nSV*d uint8 pixels, nSV*C float32 alphas, C float32 biases."""
import json, struct, sys

import numpy as np

GAMMAS = (2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4)
LAMS = (1e-3, 1e-2, 1e-1)
PRUNE_REL = 1e-4
MAX_SV = 3000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def rbf(A, B, gamma):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    np.maximum(d2, 0.0, out=d2)
    return np.exp(-gamma * d2)


def fit(X, Y, gamma, lam):
    n = X.shape[0]
    K = rbf(X, X, gamma)
    A = K + lam * n * np.eye(n)
    alpha = np.linalg.solve(A, Y)
    b = (Y - K @ alpha).mean(axis=0)
    return alpha, b, K


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C, d = card["classes"], card["input"]["bytes"]
    Xf = X.astype(np.float64) / 16.0
    n = len(X)
    Y = -np.ones((n, C))
    Y[np.arange(n), y] = 1.0

    # tune on the card's tuning split: last 20% of train.in in file order
    cut = n - n // 5
    best, bgamma, blam = -1.0, GAMMAS[0], LAMS[0]
    for gamma in GAMMAS:
        Ktr = rbf(Xf[:cut], Xf[:cut], gamma)
        Kte = rbf(Xf[cut:], Xf[:cut], gamma)
        for lam in LAMS:
            alpha = np.linalg.solve(Ktr + lam * cut * np.eye(cut), Y[:cut])
            pred = (Kte @ alpha + (Y[:cut] - Ktr @ alpha).mean(0)).argmax(1)
            acc = float((pred == y[cut:]).mean())
            if acc > best:
                best, bgamma, blam = acc, gamma, lam

    alpha, b, K = fit(Xf, Y, bgamma, blam)
    # prune: keep rows with any sizeable coefficient
    keep = np.abs(alpha).max(axis=1) > PRUNE_REL * np.abs(alpha).max()
    if keep.sum() > MAX_SV:
        order = np.argsort(-np.abs(alpha).max(axis=1))[:MAX_SV]
        keep = np.zeros(n, bool); keep[order] = True
    alpha, sv, b = alpha[keep], X[keep], b
    # recompute biases on the pruned model for consistency
    Kk = rbf(Xf[keep], Xf, bgamma)
    b = (Y - Kk.T @ alpha).mean(axis=0)

    nsv = int(keep.sum())
    out = struct.pack("<4i", 0x3153534C, nsv, d, C)
    out += struct.pack("<f", bgamma)
    out += sv.astype(np.uint8).tobytes()
    out += alpha.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-krr: RBF kernel ridge regression, ./infer weights.bin in.rec N
 * Header: int32 magic 0x3153534C, nSV, d, C; float32 gamma; then nSV*d uint8 pixels,
 * nSV*C float32 alphas, C float32 biases. Output: one byte per record, argmax class. */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(w, "LSS1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nsv, d, C;
    memcpy(&nsv, w + 4, 4); memcpy(&d, w + 8, 4); memcpy(&C, w + 12, 4);
    float gamma; memcpy(&gamma, w + 16, 4);
    if (nsv < 1 || d < 1 || C < 1 || C > 256 || gamma <= 0.0f ||
        nw != 20L + (long)nsv * d + 4L * nsv * C + 4L * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *px = w + 20;
    const unsigned char *pa = px + (long)nsv * d;
    const unsigned char *pb = pa + 4L * nsv * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            float b; memcpy(&b, pb + 4L * c, 4);
            score[c] = b;
        }
        for (int v = 0; v < nsv; v++) {
            const unsigned char *pj = px + (long)v * d;
            long d2 = 0;
            for (int j = 0; j < d; j++) { int e = (int)xi[j] - (int)pj[j]; d2 += e * e; }
            float kv = expf(-gamma * (float)d2);
            for (int c = 0; c < C; c++) {
                float a; memcpy(&a, pa + (4L * v + c) * 4, 4);
                score[c] += a * kv;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```