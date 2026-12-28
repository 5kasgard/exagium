```hypothesis
Family: label-rbfkm — an RBF classifier whose centers come from deterministic seeded k-means (++ init, Lloyd refinement) on /16-scaled pixels, with per-center widths from member spread and a softmax head trained by Adam. Optdigits digits are tight clusters in 64-dim count space, so ~32–64 Gaussian centers should separate them nearly as well as an MLP while inference costs only k*64 fused-multiply-adds plus k exps (≈20k Ir/item, well under gbdt's 41.7k). k is chosen on the card's tuning split (last 20% of train), then retrained on all of train with seed 1 for byte-identical weights. Failure signature: if tuning accuracy at the best k stays ≤0.979 (gbdt) or the whole family runs but sits below mlp16's cost-accuracy point, the cluster assumption is too weak and this family does not earn a slot.
```

```python
"""label-rbfkm: RBF classifier with seeded k-means centers for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Pixels scaled to [0,1] by /16 (optdigits counts 0..16). Centers: k-means++ init + 25 Lloyd steps
(numpy default_rng(1)); widths: mean squared distance of members + 0.25, beta = 0.5/sigma.
Softmax on RBF activations, Adam lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n)).
k tuned on last 20% of train (file order), then retrained on all of train.
Weights: int32 magic 0x52424631, d, k, C; float32 centers[k][64], beta[k], W2[k][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
KS = (16, 32, 48, 64, 96)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sqdists(X, C):
    # ||x-c||^2 = ||x||^2 + ||c||^2 - 2 x.c
    return (X * X).sum(1)[:, None] + (C * C).sum(1)[None, :] - 2.0 * (X @ C.T)


def kmeans(X, k, rng):
    n = len(X)
    idx = int(rng.integers(n))
    centers = [X[idx].copy()]
    d2 = sqdists(X, X[idx:idx + 1])[:, 0]
    for _ in range(1, k):
        s = d2.sum()
        if s <= 0:
            idx = int(rng.integers(n))
        else:
            idx = int(rng.choice(n, p=d2 / s))
        centers.append(X[idx].copy())
        d2 = np.minimum(d2, sqdists(X, X[idx:idx + 1])[:, 0])
    C = np.array(centers)
    for _ in range(25):
        lab = sqdists(X, C).argmin(1)
        for j in range(k):
            m = X[lab == j]
            if len(m):
                C[j] = m.mean(0)
    return C


def fit(X, y, C_n, k, seed):
    rng = np.random.default_rng(seed)
    Cn = kmeans(X, k, rng)
    d2 = sqdists(X, Cn)
    lab = d2.argmin(1)
    beta = np.empty(k)
    for j in range(k):
        m = d2[lab == j, j]
        beta[j] = 0.5 / (m.mean() + 0.25) if len(m) else 0.5 / 0.25
    H = np.exp(-beta[None, :] * d2)
    n, h = H.shape
    W2 = np.zeros((h, C_n), np.float64)
    b2 = np.zeros(C_n, np.float64)
    mW = np.zeros_like(W2); vW = np.zeros_like(W2)
    mb = np.zeros_like(b2); vb = np.zeros_like(b2)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = H[idx], y[idx]
            S = z @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy))
            gW = z.T @ g + L2 * W2
            gb = g.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W2 -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b2 -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return Cn, beta, W2, b2


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64) / 16.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    nt = n - n // 5  # tuning split: last 20% in file order
    best_k, best_acc = KS[0], -1.0
    for k in KS:
        if k > nt:
            continue
        Cn, beta, W2, b2 = fit(X[:nt], y[:nt], C, k, SEED)
        H = np.exp(-beta[None, :] * sqdists(X[nt:], Cn))
        acc = float((H.argmax(1) == y[nt:]).mean())
        if acc > best_acc:
            best_k, best_acc = k, acc
    Cn, beta, W2, b2 = fit(X, y, C, best_k, SEED)
    out = struct.pack("<4i", 0x52424631, d, best_k, C)
    out += Cn.astype("<f4").tobytes() + beta.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbfkm inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x52424631, d, k, C; float32 centers[k][d], beta[k], W2[k][C], b2[C].
 * Pixels scaled /16; hidden h_j = expf(-beta_j * ||x-c_j||^2); softmax scores; first max wins. */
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
    if (nw < 16 || hd[0] != 0x52424631) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = hd[1], k = hd[2], C = hd[3];
    if (d < 1 || d > 65536 || k < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)k * d + k + (long)k * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *ctr = (const float *)(hd + 4);
    const float *beta = ctr + (long)k * d;
    const float *W2 = beta + k;
    const float *b2 = W2 + (long)k * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * k), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        for (int j = 0; j < k; j++) {
            const float *c = ctr + (long)j * d;
            float dd = 0.0f;
            for (int t = 0; t < d; t++) {
                float e = xi[t] / 16.0f - c[t];
                dd += e * e;
            }
            h[j] = expf(-beta[j] * dd);
        }
        float best = -1e30f; unsigned char bc = 0;
        for (int c = 0; c < C; c++) {
            float sc = b2[c];
            for (int j = 0; j < k; j++) sc += h[j] * W2[(long)j * C + c];
            s[c] = sc;
        }
        for (int c = 1; c < C; c++) if (s[c] > best) { best = s[c]; bc = (unsigned char)c; }
        put_rec(stdout, &bc, 1);
    }
    return 0;
}
```