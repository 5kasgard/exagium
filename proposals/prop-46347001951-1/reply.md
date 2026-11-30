```hypothesis
Family: label-lda (Linear Discriminant Analysis with z-scored features).
Why: LDA is a linear classifier that models class-conditional Gaussians with shared covariance, often optimal for such data. The optdigits features are pixel counts that, after z-scoring, may approximate this assumption. Training is deterministic (closed-form with regularization) and inference cost is identical to label-linear (single dot product via lookup tables).
Failure: If dev accuracy ≤ 0.9613 (label-linear), the Gaussian assumption is too violated.
```

```python
"""LDA family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: no randomness, single thread.
Encoding: ordinal z-scored per training statistics, folded into lookup tables.
LDA with shrinkage (lambda=1e-3) on encoded features. Exported as table family (H=0)."""
import json, math, struct, sys

import numpy as np

LAMBDA = 1e-3  # shrinkage for pooled covariance


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    # Build per-feature encoding matrices (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    # Encoded design matrix
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float64)
    n, k = Z.shape  # k == d because all ordinal

    # Class statistics
    priors = np.zeros(C, dtype=np.float64)
    means = np.zeros((C, k), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        priors[c] = mask.sum() / n
        means[c] = Z[mask].mean(axis=0)

    overall_mean = Z.mean(axis=0)

    # Pooled covariance
    cov = np.zeros((k, k), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        Zc = Z[mask] - means[c]
        cov += Zc.T @ Zc
    cov /= (n - C)

    # Shrinkage
    cov.flat[::k+1] += LAMBDA

    # Solve for weights: w_c = inv(cov) @ means[c]
    inv_cov = np.linalg.inv(cov)
    W_enc = inv_cov @ means.T   # shape (k, C)

    # Biases: b_c = -0.5 * mu_c^T @ inv_cov @ mu_c + log(prior_c)
    b = np.zeros(C, dtype=np.float64)
    for c in range(C):
        b[c] = -0.5 * means[c] @ inv_cov @ means[c] + math.log(priors[c])

    # Fold encoding into lookup tables T[d][256][C] and biases b1[C]
    T = np.zeros((d, 256, C), dtype=np.float32)
    off = 0
    for j, E in enumerate(enc):
        w_j = W_enc[off:off + E.shape[1], :]   # (d_j, C)
        T[j] = (E @ w_j).astype(np.float32)
        off += E.shape[1]

    # Adjust biases for the encoding constants (since E includes centering)
    # The encoding is (v - mu)/sd, so contribution is w * (v - mu)/sd = w/sd * v - w*mu/sd.
    # The constant term -w*mu/sd is already included in T when v=0? Actually T[j][v] = E[v] @ w.
    # E[v] = (v - mu)/sd for ordinal. So T[j][v] = w * (v - mu)/sd.
    # The score sum_j T[j][xi[j]] + b = sum_j w*(xi[j]-mu)/sd + b.
    # This matches the LDA discriminant if b is the LDA bias.
    # So we keep b as computed.
    b1 = b.astype(np.float32)

    # Pack weights: magic, d, H=0, C
    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```