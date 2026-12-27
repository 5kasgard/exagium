```hypothesis
Family: label-rbfnet — an RBF network. k-means (k-means++ init, fixed seed) finds M=120 prototypes
in the 64-d pixel space; each hidden unit is exp(-||x-p||^2 / (2 sigma_i^2)) with local width
sigma_i = mean distance to its 8 nearest prototypes (clamped); the readout is ridge regression
(closed form, lam=1) onto one-hot targets, trained on all of train.in.
Why it should do well: optdigits classes are near-Gaussian blobs in pixel space, so a few dozen
local kernels plus a linear readout matches MLP accuracy (dev ~0.98) while inference is only
M distance evaluations (M*64 sub-adds, M exp, M*10 mults) — about 15k Ir/item, well under
label-gbdt's 41743, and near label-mlp16's 8686 with a different (smoother, complementary) basis.
Tuning split is unused; all constants are fixed, satisfying the settings rule vacuously.
Failure signature: dev accuracy < ~0.975 (RBF width or k-means fit too coarse) or >20k Ir/item
(too many prototypes) would show the family does not sit on the accuracy-cost front.
```
```python
"""label-rbfnet: RBF network for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
k-means++ prototypes (fixed seed, fixed iterations) + local Gaussian widths + closed-form ridge readout.
weights.bin: int32 magic 0x31564252 ('RBV1' little-endian read as 0x31564252? packed as <4i: magic,M,d,C),
then float32 proto[M*d], sigma[M], W[(M+1)*C] (last row = bias)."""
import json, struct, sys
import numpy as np

M, KMEANS_IT, SEED, LAM, KNN_SIGMA, SIG_MIN = 120, 25, 1, 1.0, 8, 1e-2
MAGIC = 0x31564252  # "RBV1"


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    rng = np.random.default_rng(SEED)

    # k-means++ init
    proto = np.empty((M, d))
    proto[0] = X[rng.integers(n)]
    d2 = ((X - proto[0]) ** 2).sum(1)
    for m in range(1, M):
        p = d2 / d2.sum()
        proto[m] = X[rng.choice(n, p=p)]
        nd = ((X - proto[m]) ** 2).sum(1)
        d2 = np.minimum(d2, nd)
    # Lloyd iterations (deterministic argmin ties: first index)
    for _ in range(KMEANS_IT):
        dist = ((X[:, None, :] - proto[None, :, :]) ** 2).sum(2)
        lab = dist.argmin(1)
        for m in range(M):
            sel = X[lab == m]
            if len(sel):
                proto[m] = sel.mean(0)
            else:  # re-seed empty cluster at the point farthest from its prototype
                proto[m] = X[dist[np.arange(n), lab].argmax()]

    # local widths: mean distance to KNN_SIGMA nearest other prototypes
    pd = np.sqrt(((proto[:, None, :] - proto[None, :, :]) ** 2).sum(2))
    np.fill_diagonal(pd, np.inf)
    pd.sort(1)
    sigma = np.maximum(pd[:, :KNN_SIGMA].mean(1), SIG_MIN)

    Phi = np.exp(-((X[:, None, :] - proto[None, :, :]) ** 2).sum(2) / (2 * sigma ** 2))
    Phi = np.concatenate([Phi, np.ones((n, 1))], axis=1)  # bias column
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    A = Phi.T @ Phi + LAM * np.eye(M + 1)
    W = np.linalg.solve(A, Phi.T @ Y)  # (M+1, C)

    out = struct.pack("<4i", MAGIC, M, d, C)
    out += proto.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbfnet inference: ./infer weights.bin in.rec N
 * Record: d bytes. Hidden: exp(-||x-p||^2/(2 sigma^2)) over M prototypes; readout W (M rows + bias).
 * Output record: 1 byte, argmax class (first max wins). Format: see train.py. */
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
    if (nw < 16 || hd[0] != 0x31564252) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t M = hd[1], d = hd[2], C = hd[3];
    if (M < 1 || M > 100000 || d < 1 || d > 65536 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)M * d + M + (long)(M + 1) * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *proto = (const float *)(hd + 4);
    const float *sigma = proto + (long)M * d;
    const float *W = sigma + M;
    const float *bias = W + (long)M * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * M);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int m = 0; m < M; m++) {
            const float *p = proto + (long)m * d;
            float dd = 0.0f;
            for (int j = 0; j < d; j++) { float e = xi[j] - p[j]; dd += e * e; }
            float z = dd / (2.0f * sigma[m] * sigma[m]);
            h[m] = z < 60.0f ? expf(-z) : 0.0f;
        }
        for (int c = 0; c < C; c++) s[c] = bias[c];
        for (int m = 0; m < M; m++) {
            float hv = h[m];
            if (hv > 0.0f) {
                const float *wm = W + (long)m * C;
                for (int c = 0; c < C; c++) s[c] += hv * wm[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```