```hypothesis
Family: label-quadridge — explicit degree-2 polynomial ridge regression (one-vs-rest, closed form).
All 2080 cross/diagonal products of the 64 z-scored pixels plus linear+bias terms, standardized, solved by
primal ridge (Phi^T Phi + λI) W = Phi^T Y. Optdigits digits are nearly linearly separable after x_i*x_j
features (poly kernels historically ~0.98-0.99 here), and the closed form is deterministic and fast (~2 Gram
computations). λ ∈ {0.01..100} and the number F of kept quadratic features (pruned by per-feature weight-norm
across classes) are chosen on the card's tuning split only, then retrained on all of train.
Inference costs ~10*F mults/item: F≈512 gives ~12k instructions/item, well under label-gbdt's 41.7k, at
 hoped-for accuracy ≥0.98. Falsified if tuning-split accuracy of the full quadratic model stays below 0.979
 (then quadratic features add nothing over linear on this task).
```
```python
"""label-quadridge: one-vs-rest ridge regression on explicit degree-2 polynomial features.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single thread, stdlib+numpy)
Features: bias, 64 z-scored pixels, all 2080 products x_i*x_j (i<=j), each standardized on the training data.
lambda and the number F of kept quadratic features (ranked by across-class weight norm) are picked on the last
20% of train.in (file order), then the model is retrained on all of train.
Weights: int32 magic 0x32525150 ('PQR2'), d, C, F; float32 mu[d], sd[d], B[C], V[d*C];
then F descriptors (uint16 i, uint16 j, float32 qmu, float32 qsd) and float32 W[F*C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import itertools, json, struct, sys

import numpy as np

MAGIC = 0x32525150
LAMBDAS = [0.01, 0.1, 1.0, 10.0, 100.0]
FS = [256, 512, 1024, None]  # None = keep all quadratic features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_phi(X):
    d = X.shape[1]
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    Z = (X - mu) / sd
    cols = [np.ones((len(X), 1))]
    for i in range(d):
        cols.append(Z[:, i:i + 1] * Z[:, i:])
    Phi = np.concatenate(cols, axis=1)
    qmu = Phi[:, 1 + d:].mean(0)
    qsd = Phi[:, 1 + d:].std(0)
    qsd = np.where(qsd == 0, 1.0, qsd)
    Phi[:, 1 + d:] = (Phi[:, 1 + d:] - qmu) / qsd
    stats = (mu, sd, qmu, qsd)
    return Phi, stats


def solve_ridge(Phi, Y, lam):
    G = Phi.T @ Phi
    G[np.diag_indices_from(G)] += lam
    return np.linalg.solve(G, Phi.T @ Y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    pairs = [(i, j) for i in range(d) for j in range(i, d)]

    ntr = n - n // 5  # tuning split = last 20%, file order
    Phi_tr, _ = build_phi(X[:ntr])
    Gs, bs = None, None
    accs = {}
    Phi_va = None
    for lam in LAMBDAS:
        W = solve_ridge(Phi_tr, Y[:ntr], lam)
        if Phi_va is None:
            # validation features must use training-subset standardization
            mu, sd, qmu, qsd = (X[:ntr].mean(0), None, None, None)
            sd = X[:ntr].std(0); sd = np.where(sd == 0, 1.0, sd)
            Zv = (X[ntr:] - mu) / sd
            cols = [np.ones((n - ntr, 1))]
            for i in range(d):
                cols.append(Zv[:, i:i + 1] * Zv[:, i:])
            Pv = np.concatenate(cols, axis=1)
            qmu = Pv[:, 1 + d:].mean(0)
            qsd = Pv[:, 1 + d:].std(0)
            qsd = np.where(qsd == 0, 1.0, qsd)
            Pv[:, 1 + d:] = (Pv[:, 1 + d:] - qmu) / qsd
            Phi_va = Pv
        cn = np.sqrt((W[1 + d:] ** 2).sum(1))
        order = np.argsort(-cn, kind="stable")
        for F in FS:
            kept = order if F is None else order[:F]
            Sc = Phi_va[:, 1 + d:][:, kept] @ W[1 + d:][kept] + Phi_va[:, :1 + d] @ W[:1 + d]
            acc = float((Sc.argmax(1) == y[ntr:]).mean())
            key = (acc, -F if F is not None else -len(pairs), -LAMBDAS.index(lam))
            accs[key] = (lam, F if F is not None else len(pairs), kept if F is not None else np.arange(len(pairs)))
    best_key = max(accs)
    lam, F, _ = accs[best_key]

    Phi, (mu, sd, qmu, qsd) = build_phi(X)
    W = solve_ridge(Phi, Y, lam)
    cn = np.sqrt((W[1 + d:] ** 2).sum(1))
    order = np.argsort(-cn, kind="stable")
    kept = order[:F]

    B = W[0].astype(np.float32)
    V = W[1:1 + d].T.astype(np.float32)  # d x C, feature-major
    Wq = W[1 + d:][kept].astype(np.float32)
    out = struct.pack("<4i", MAGIC, d, C, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += B.astype("<f4").tobytes() + V.astype("<f4").tobytes()
    for f in kept:
        i, j = pairs[f]
        out += struct.pack("<HHff", i, j, float(qmu[f]), float(qsd[f]))
    out += Wq.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-quadridge inference: ./infer weights.bin in.rec N
 * Reads the PQR2 weights written by train.py, scores each d-byte record with
 * s[c] = B[c] + sum_i xt[i]*V[i*C+c] + sum_f W[f*C+c] * (xt[i_f]*xt[j_f]-qmu_f)/qsd_f,
 * writes one byte (argmax class, first max wins) per record. */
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
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    if (N < 0) { fprintf(stderr, "bad N\n"); return 2; }
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t h0, hd, hC, hF;
    memcpy(&h0, wb, 4); memcpy(&hd, wb + 4, 4); memcpy(&hC, wb + 8, 4); memcpy(&hF, wb + 12, 4);
    if (h0 != 0x32525150) { fprintf(stderr, "bad weights magic\n"); return 3; }
    long d = hd, C = hC, F = hF;
    if (d < 1 || d > 4096 || C < 1 || C > 256 || F < 0 ||
        nw != 16 + 4L * (2 * d + C + d * C) + 12L * F + 4L * F * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + d, *B = sd + d, *V = B + C;
    const unsigned char *desc = (const unsigned char *)(V + d * C);
    const float *Wq = (const float *)(desc + 12 * F);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xt = malloc(sizeof(float) * d);
    float *s = malloc(sizeof(float) * C);
    for (long it = 0; it < N; it++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != d) { fprintf(stderr, "item %ld is %u bytes, not %ld\n", it, k, d); return 3; }
        for (long i = 0; i < d; i++) xt[i] = ((float)xi[i] - mu[i]) / (sd[i] != 0.0f ? sd[i] : 1.0f);
        for (long c = 0; c < C; c++) {
            float v = B[c];
            for (long i = 0; i < d; i++) v += xt[i] * V[i * C + c];
            s[c] = v;
        }
        for (long f = 0; f < F; f++) {
            const unsigned char *p = desc + 12 * f;
            uint16_t i = p[0] | (uint16_t)p[1] << 8, j = p[2] | (uint16_t)p[3] << 8;
            float qmu, qsd;
            memcpy(&qmu, p + 4, 4); memcpy(&qsd, p + 8, 4);
            if (i >= d || j >= d) { fprintf(stderr, "bad feature index\n"); return 3; }
            float qv = (xt[i] * xt[j] - qmu) / (qsd != 0.0f ? qsd : 1.0f);
            const float *wf = Wq + f * C;
            for (long c = 0; c < C; c++) s[c] += qv * wf[c];
        }
        unsigned char best = 0;
        for (long c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```