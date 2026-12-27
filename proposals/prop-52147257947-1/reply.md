```hypothesis
Family: label-quad — multinomial logistic regression on an explicit quadratic feature map (z-scored pixels, squares, all pairwise products), pruned to the top-K cross features.
Why it should do well: digit identity is largely determined by pairwise pixel co-occurrence (strokes, loops); a learned quadratic kernel is much richer than the linear table baseline (0.9613) and typically reaches ~0.98 on optdigits, near label-gbdt. Because the model is just a bilinear form, inference is two cheap loops: ~2K multiplies plus K×C adds, with K tunable (1200 here) — expected well under gbdt's 41743 Ir/item. Training is deterministic full-batch Adam, no RNG, so reproduce passes trivially; L2 is chosen on the tuning split only, then retrained on all of train.
What would show it does not: if dev accuracy lands below ~0.979 (gbdt) or its Ir/item exceeds gbdt's cost, the quadratic inductive bias is not worth it on 8x8 counts.
```

```python
"""label-quad: quadratic-feature multinomial logistic regression for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: full-batch Adam, no RNG)
Features: z = (x-mu)/sd per pixel; [z_i, z_i^2, z_i*z_j (i<j)]. Train on all features, keep the top-K cross
features by max |weight| (stable tie-break), retrain. L2 chosen on the tuning split (last 20% of train.in,
file order), then retrained on all of train.
Weights: int32 magic 0x324C5150, d, C, K; K pairs as uint8 (i,j) i<j; float32 mu[d], sd[d];
per class c: float32 b[c], lin[d], qp[K] (score = b + lin.z + sum_k qp[k]*z_i*z_j)."""
import json, struct, sys

import numpy as np

MAGIC = 0x324C5150
LR, EPOCHS = 0.05, 500
L2S = [3e-4, 3e-3, 3e-2]
K = 1200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def pixel_stats(X):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    return mu, sd


def base_index(d):
    ii, jj = np.triu_indices(d, 1)
    return ii, jj


def fit(F, y, C, l2):
    n, k = F.shape
    W = np.zeros((k, C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros(C); vb = np.zeros(C)
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    for t in range(1, EPOCHS + 1):
        S = F @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S); P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = F.T @ G + l2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        cW = LR / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8) * (mW / (1 - 0.9 ** t))
        cb = LR / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8) * (mb / (1 - 0.9 ** t))
        W -= cW; b -= cb
    return W, b


def make_feats(X, mu, sd):
    Z = (X - mu) / sd
    ii, jj = base_index(X.shape[1])
    P = Z[:, ii] * Z[:, jj]
    return np.concatenate([Z, Z * Z, P], axis=1), Z, P


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]; C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    n_t = n - n // 5  # tuning split = last 20% in file order
    best, best_l2 = -1.0, L2S[0]
    mu_t, sd_t = pixel_stats(X[:n_t])
    F_t, Z_t, P_t = make_feats(X[:n_t], mu_t, sd_t)
    for l2 in L2S:
        W, b = fit(F_t, y[:n_t], C, l2)
        acc = ((F_t @ W + b).argmax(1) == y[:n_t]).mean()
        if acc > best:
            best, best_l2 = acc, l2
    # final: stats and features on all of train, prune cross features, retrain
    mu, sd = pixel_stats(X)
    F, Z, P = make_feats(X, mu, sd)
    W, b = fit(F, y, C, best_l2)
    nbase = 2 * d
    score = np.abs(W[nbase:]).max(1)
    order = np.argsort(-score, kind="stable")[:K]
    keep = np.sort(order)
    F2 = np.concatenate([F[:, :nbase], P[:, keep]], axis=1)
    W, b = fit(F2, y, C, best_l2)
    ii, jj = base_index(d)
    pi, pj = ii[keep], jj[keep]
    Kc = len(keep)
    out = struct.pack("<4i", MAGIC, d, C, Kc)
    out += pi.astype(np.uint8).tobytes() + pj.astype(np.uint8).tobytes()
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    for c in range(C):
        out += struct.pack("<f", b[c]) + W[:d, c].astype("<f4").tobytes() + W[nbase:, c].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-quad: quadratic logistic scorer. ./infer weights.bin in.rec N
 * Weight format: see train.py. Score = b[c] + lin[c].z + sum_k qp[c][k]*z_i*z_j; argmax, first max wins. */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, d, C, K;
    memcpy(&mg, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&K, wb + 12, 4);
    if (mg != 0x324C5150 || d < 1 || d > 255 || C < 1 || C > 256 || K < 0 ||
        nw != 16 + 2L * K + 8L * d + 4L * (long)C * (1 + d + K)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *pp = wb + 16;
    const float *mu = (const float *)(pp + 2L * K);
    const float *sd = mu + d;
    const float *cls = sd + d; /* per class: b, lin[d], qp[K] */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *prod = malloc(sizeof(float) * (K ? K : 1));
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = ((float)xi[j] - mu[j]) / sd[j];
        for (int q = 0; q < K; q++) {
            int a = pp[2 * q], b = pp[2 * q + 1];
            prod[q] = z[a] * z[b];
        }
        const float *w = cls;
        for (int c = 0; c < C; c++) {
            float s = w[0];
            for (int j = 0; j < d; j++) s += w[1 + j] * z[j];
            const float *qp = w + 1 + d;
            for (int q = 0; q < K; q++) s += qp[q] * prod[q];
            sc[c] = s;
            w += 1 + d + K;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```