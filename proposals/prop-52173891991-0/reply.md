```hypothesis
Family: label-lvq — Learning Vector Quantization (codebook of per-class prototypes, k-means init + LVQ1/LVQ2 refinement).
Why here: optdigits is 64-dim, 10 well-separated classes; a few hundred tuned prototypes should approach kNN accuracy
(label-knn 0.9718) while inference is O(P*d) float ops (~a few thousand instructions/item), i.e. kNN-level accuracy at
~100x lower cost than kNN and below label-gbdt's 41743 Ir/item. Hyperparameter (prototypes/class in {8,16,32}) is
chosen on the card's tuning split (last 20% of train.in in file order), then retrained on all of train; fixed seeds,
numpy only, so reproduce gives byte-identical weights. Failure mode: if tuned-split accuracy of LVQ stays clearly
below kNN's (e.g. <0.96 dev) while costing more than label-linear's ~5k Ir/item, the prototype count needed for
digit-quality boundaries is too high and the family does not pay for itself.
```
```python
"""label-lvq: Learning Vector Quantization for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread, numpy only)
Pipeline: k-means init of P prototypes per class, then vectorized LVQ1+LVQ2 refinement. P per class is chosen on the
card's tuning split (last 20% of train.in in file order) among {8,16,32} by accuracy there, then retrained on all of
train. Weights: int32 magic 0x4C563121, M (total prototypes), d, C; float32 protos[M][d]; int32 label[M]."""
import json, os, struct, sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np

SEED, EPOCHS, LR0, DECAY, PS = 1, 40, 0.3, 0.92, (8, 16, 32)
MAGIC = 0x4C563121


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(Xc, P, rng):
    m = Xc.shape[0]
    P = min(P, m)
    prot = np.empty((P, Xc.shape[1]), np.float32)
    prot[0] = Xc.mean(0)
    if P > 1:
        idx = rng.choice(m, P - 1, replace=False)
        prot[1:] = Xc[idx]
    for _ in range(30):
        D = ((Xc[:, None, :] - prot[None, :, :]) ** 2).sum(-1)
        a = D.argmin(1)
        newp = prot.copy()
        for j in range(P):
            s = Xc[a == j]
            if len(s):
                newp[j] = s.mean(0)
        if np.allclose(newp, prot):
            prot = newp
            break
        prot = newp
    return prot


def train_lvq(X, y, P, rng):
    M = 0
    prots, labs = [], []
    for c in np.unique(y):
        pc = kmeans(X[y == c], P, rng)
        prots.append(pc)
        labs.append(np.full(len(pc), c, np.int32))
        M += len(pc)
    prot = np.concatenate(prots).astype(np.float32)
    lab = np.concatenate(labs)
    x2 = (X.astype(np.float32) ** 2).sum(1)
    lr = LR0
    for _ in range(EPOCHS):
        p2 = (prot ** 2).sum(1)
        D = x2[:, None] + p2[None, :] - 2.0 * (X @ prot.T)
        jmin = D.argmin(1)
        mask = lab[None, :] == y[:, None]
        Dm = np.where(mask, D, np.inf)
        jcor = Dm.argmin(1)
        correct = lab[jmin] == y
        diff = X - prot[jmin]
        upd = np.where(correct[:, None], diff, -diff) * np.float32(lr)
        np.add.at(prot, jmin, upd.astype(np.float32))
        bad = ~correct
        if bad.any():
            np.add.at(prot, jcor[bad], (lr * 0.5 * diff[bad]).astype(np.float32))
        lr *= DECAY
    return prot, lab


def predict(prot, lab, X):
    p2 = (prot ** 2).sum(1)
    x2 = (X.astype(np.float32) ** 2).sum(1)
    D = x2[:, None] + p2[None, :] - 2.0 * (X @ prot.T)
    return lab[D.argmin(1)]


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    split = n - n // 5  # tuning split: last 20% in file order
    Xa, ya, Xt, yt = X[:split], y[:split], X[split:], y[split:]
    best, bestP = -1.0, PS[0]
    for P in PS:
        rng = np.random.default_rng(SEED)
        prot, lab = train_lvq(Xa, ya, P, rng)
        acc = float((predict(prot, lab, Xt) == yt).mean())
        if acc > best:
            best, bestP = acc, P
    rng = np.random.default_rng(SEED)
    prot, lab = train_lvq(X, y, bestP, rng)
    out = struct.pack("<4i", MAGIC, len(prot), X.shape[1], card["classes"])
    out += prot.astype("<f4").tobytes() + lab.astype("<i4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Nearest prototype (squared Euclidean, first minimum wins); output record is one byte, the prototype's class label.
 * Weights: int32 magic 0x4C563121, M, d, C; float32 protos[M][d]; int32 label[M]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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
    if (nw < 16 || hd[0] != 0x4C563121) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t M = hd[1], d = hd[2], C = hd[3];
    if (M < 1 || d < 1 || C < 1 || C > 256 || nw != 16 + 4L * ((long)M * d + M)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *P = (const float *)(hd + 4);
    const int32_t *lab = (const int32_t *)(P + (long)M * d);
    for (long m = 0; m < M; m++)
        if (lab[m] < 0 || lab[m] >= C) { fprintf(stderr, "bad label\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best = 1e30f; int32_t bl = lab[0];
        for (long m = 0; m < M; m++) {
            const float *p = P + m * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float t = (float)xi[j] - p[j];
                dist += t * t;
            }
            if (dist < best) { best = dist; bl = lab[m]; }
        }
        unsigned char ob = (unsigned char)bl;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```