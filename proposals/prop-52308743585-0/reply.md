```hypothesis
Family: label-pcares — PCA-residual features + multinomial logistic regression.
Idea: normal windows are noisy sinusoids, a low-dimensional manifold. Fit the mean and top-8
principal components of the label-0 training windows; per window compute the residual after
projecting out that subspace. Features are the residual, its square, and its norm (spike =
single-point residual, level shift = coherent residual along DC, frequency change = broadband
residual), then a weighted logistic head handles the 10% imbalance. Unlike label-linear, the
model is not a per-byte lookup on raw values; it uses cross-position structure, so it should
separate all three anomaly types with far fewer effective parameters and lower inference cost
(one d×r projection instead of a d×256×C table walk). Falsification: if dev accuracy is at or
below label-linear's, the residual features do not capture the injected anomalies and the
family fails.
```

```python
"""label-pcares: PCA-residual features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, numpy only)
Mean and top-R PCs are fit on label-0 training windows (in decoded value units v = b*8/255-4).
Features per window: residual vector (d), squared residual (d), residual norm (1), standardized.
Weighted softmax regression (Adam, minibatch, L2) handles class imbalance.
Weights format: int32 magic 0x31524350, d, R, C; float32 mu[d], V[R*d] (row-major R x d),
fm[nf], fs[nf], W[nf*C], b[C].  nf = 2*d + 1."""
import json, struct, sys

import numpy as np

R_PC, EPOCHS, LR, L2, BATCH, SEED = 8, 400, 0.05, 1e-3, 256, 1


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
    X = X * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)

    Xn = X[y == 0]
    mu = Xn.mean(axis=0)
    Xc0 = Xn - mu
    cov = (Xc0.T @ Xc0) / max(1, len(Xn))
    evals, evecs = np.linalg.eigh(cov)          # eigh is deterministic for a fixed matrix
    V = np.ascontiguousarray(evecs[:, ::-1][:, :R_PC].T)   # R x d
    Xc = X - mu
    P = Xc @ V.T
    res = Xc - P @ V
    F = np.concatenate([res, res * res, np.linalg.norm(res, axis=1, keepdims=True)], axis=1)
    nf = F.shape[1]
    fm, fs = F.mean(axis=0), F.std(axis=0)
    fs[fs < 1e-9] = 1.0
    Fs = ((F - fm) / fs).astype(np.float64)

    npos = max(1, int((y == 1).sum()))
    sw = np.where(y == 1, (n - npos) / npos, 1.0)
    sw = sw / sw.sum() * n

    rng = np.random.default_rng(SEED)
    W = np.zeros((nf, C))
    b = np.zeros(C)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    Y = np.eye(C)[y]
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zb, yb, wb = Fs[idx], Y[idx], sw[idx]
            S = zb @ W + b
            S = S - S.max(axis=1, keepdims=True)
            Pr = np.exp(S)
            Pr /= Pr.sum(axis=1, keepdims=True)
            G = (Pr - yb) * wb[:, None] / wb.sum()
            gW = zb.T @ G + L2 * W
            gb = G.sum(axis=0)
            t += 1
            for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x31524350, d, R_PC, C)
    out += mu.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += fm.astype("<f4").tobytes()
    out += fs.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-pcares inference: ./infer weights.bin in.rec N
 * Per record (d bytes, decoded v = b*8/255 - 4): center by mu, project out R PCs,
 * build features [res, res^2, |res|], standardize, argmax of logistic scores.
 * Format: see train.py. Validates weights size; never reads past buffers. */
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
    if (nw < 16 || memcmp(wb, "PCAR", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, R, C;
    memcpy(&d, wb + 4, 4); memcpy(&R, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (d < 1 || d > 4096 || R < 0 || R > d || C < 1 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long nf = 2L * d + 1;
    if (nw != 16L + 4L * (d + (long)R * d + 2 * nf + (long)nf * C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16);
    const float *V = mu + d;
    const float *fm = V + (long)R * d;
    const float *fs = fm + nf;
    const float *W = fs + nf;
    const float *b = W + (long)nf * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xc = malloc(sizeof(float) * d);
    float *p = malloc(sizeof(float) * (R ? R : 1));
    float *res = malloc(sizeof(float) * d);
    float *f = malloc(sizeof(float) * nf);
    float *s = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xc[j] = (float)xi[j] * (8.0f / 255.0f) - 4.0f - mu[j];
        for (int r = 0; r < R; r++) {
            float acc = 0.0f;
            const float *vr = V + (long)r * d;
            for (int j = 0; j < d; j++) acc += vr[j] * xc[j];
            p[r] = acc;
        }
        for (int j = 0; j < d; j++) {
            float pr = 0.0f;
            for (int r = 0; r < R; r++) pr += V[(long)r * d + j] * p[r];
            res[j] = xc[j] - pr;
        }
        double e2 = 0.0;
        for (int j = 0; j < d; j++) { f[j] = res[j]; f[d + j] = res[j] * res[j]; e2 += (double)res[j] * res[j]; }
        f[2 * d] = (float)sqrt(e2);
        for (int q = 0; q < C; q++) s[q] = b[q];
        for (long q2 = 0; q2 < nf; q2++) {
            float fv = (f[q2] - fm[q2]) / fs[q2];
            if (C == 2) {
                s[0] += fv * W[q2]; s[1] += fv * W[nf + q2];
            } else {
                for (int c = 0; c < C; c++) s[c] += fv * W[(long)c * nf + q2];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```