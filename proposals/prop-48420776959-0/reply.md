```hypothesis
We propose label-lda: a Linear Discriminant Analysis classifier. LDA assumes Gaussian class-conditionals with shared covariance, yielding a linear decision boundary. It is a strong classic baseline for optdigits (small feature count, many samples) and often matches or exceeds logistic regression. We add a single regularization parameter (ridge on the pooled covariance) chosen on the last 20% tuning split, then retrain on all data. The exported weights use the exact same per-byte lookup-table format as label-linear (H=0), so inference cost is identical. If dev accuracy does not exceed label-linear's 0.9613, the Gaussian assumption is too restrictive for this dataset.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
REG_CANDIDATES = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]  # ridge regularization for covariance


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_lda(X, y, C, reg):
    """Return (T, b) where T[d][256][C] and b[C] for the linear model."""
    n, d = X.shape
    # standardize per feature
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    X_std = (X - mu) / sd

    # class priors and means
    priors = np.bincount(y, minlength=C) / n
    means = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        means[c] = X_std[y == c].mean(axis=0) if np.any(y == c) else 0.0

    # pooled covariance
    Sigma = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        Xc = X_std[y == c]
        if len(Xc) > 1:
            Sigma += (Xc - means[c]).T @ (Xc - means[c])
    Sigma /= (n - C)
    Sigma += reg * np.eye(d)

    # inverse covariance
    Sigma_inv = np.linalg.pinv(Sigma)

    # weights in standardized space: W_std[d, C] = Sigma_inv @ means.T
    W_std = Sigma_inv @ means.T  # (d, C)
    # biases in standardized space
    b_std = np.zeros(C, dtype=np.float64)
    for c in range(C):
        b_std[c] = -0.5 * means[c] @ (Sigma_inv @ means[c]) + math.log(priors[c] + 1e-12)

    # convert to raw feature space: contribution of feature j value v is W_std[j, c] * (v - mu_j) / sd_j
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        scale = W_std[j] / sd[j]          # (C,)
        offset = -W_std[j] * mu[j] / sd[j]  # (C,)
        for v in range(256):
            T[j, v] = scale * v + offset
    b = (b_std + offset.sum(axis=0)).astype(np.float32)  # wait, offset is per feature, sum over j? No, bias is just b_std plus sum of offsets? Actually, the model is sum_j (W_std[j] * (v - mu_j)/sd_j) + b_std = sum_j (W_std[j]/sd_j * v - W_std[j]*mu_j/sd_j) + b_std. So the bias term is b_std - sum_j (W_std[j]*mu_j/sd_j). But we already added offset per feature? Let's recompute carefully.
    # Let's do it cleanly:
    # For each class c: score_c = sum_j (W_std[j, c] * (x_j - mu_j)/sd_j) + b_std[c]
    # = sum_j (W_std[j, c]/sd_j * x_j) + (b_std[c] - sum_j W_std[j, c]*mu_j/sd_j)
    # So we can set T[j, v, c] = W_std[j, c]/sd_j * v
    # and bias[c] = b_std[c] - sum_j W_std[j, c]*mu_j/sd_j
    # Let's redo:

    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        for c in range(C):
            T[j, :, c] = (W_std[j, c] / sd[j]) * np.arange(256, dtype=np.float32)
    bias = b_std - (W_std * mu / sd).sum(axis=0)
    b = bias.astype(np.float32)

    return T, b


def predict(X, T, b):
    n, d = X.shape
    scores = np.tile(b, (n, 1))
    for j in range(d):
        scores += T[j, X[:, j]]
    return scores.argmax(axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]

    # split: last 20% for tuning
    n = len(X_all)
    split = int(0.8 * n)
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    best_reg, best_acc = None, -1.0
    for reg in REG_CANDIDATES:
        T, b = train_lda(X_train, y_train, C, reg)
        preds = predict(X_tune, T, b)
        acc = (preds == y_tune).mean()
        if acc > best_acc:
            best_acc, best_reg = acc, reg

    # retrain on all data
    T, b = train_lda(X_all, y_all, C, best_reg)

    # write weights.bin in label-linear format (magic, d, H=0, C, T, b1)
    H = 0
    W = C  # because H=0
    magic = 0x54424C31
    header = struct.pack("<4i", magic, d, H, C)
    # T is (d, 256, C) -> flatten to (d*256*C) float32 little-endian
    body = T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* Table family (linear) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```