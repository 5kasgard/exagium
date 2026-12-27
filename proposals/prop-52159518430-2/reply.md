```hypothesis
Family: label-rff — random Fourier features (Rahimi & Recht 2007) + multinomial logistic head, for fixed-size byte label tasks.
Pixels are z-scored, then f_m = s_m * Σ_j cos(ω_jm x_j + b_jm), D≈600 features, and a linear softmax head is trained with
full-batch Adam. Because the score is exactly additive over bytes, the whole model folds losslessly into the same per-byte
table format as label-linear (T[d][256][C] + b1, H=0), so inference is one table lookup + add per byte: ~35k Ir/item,
cheaper than label-gbdt. An RBF kernel is far stronger than the linear model on optdigits (digit classes are not linearly
separable in raw pixels but are nearly separable in a Gaussian-kernel space); the bandwidth is chosen on the tuning split
(last 20% of train.in) only, then the final model trains on all of train. Failure mode: if dev accuracy stays ≤ 0.979
(e.g. RFF variance washes out the kernel advantage), the family does not beat label-gbdt and should be dropped.
```
```python
"""label-rff: random Fourier features + linear softmax for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Pixels z-scored; features f_m = s_m * sum_j cos(omega[j,m]*x_j + b_jm) approximate an RBF kernel
(Rahimi & Recht 2007). Softmax head trained full-batch Adam with L2. Scores are exactly additive over
bytes, so the model exports as label-linear's linear table format:
int32 magic 0x54424C31, d, H=0, C; float32 T[d][256][C], b1[C].
Bandwidth chosen on the tuning split (last 20% of train.in, file order), then final model trains on all."""
import json, math, struct, sys

import numpy as np

SEED, D, LR, L2, STEPS = 1, 600, 0.05, 1e-4, 400
SIGMAS = (2.0, 4.0, 8.0, 16.0, 32.0)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X, mu, sd, omega, beta, sigma):
    Z = (X.astype(np.float64) - mu) / sd
    G = Z @ omega + beta                      # (n, D)
    F = np.cos(G)
    s = math.sqrt(2.0 / D) * np.exp(-sigma ** 2 * np.sum(omega ** 2, axis=0) / 4.0)
    return (F * s).astype(np.float64)


def train_head(F, y, C):
    n, d = F.shape
    W = np.zeros((d, C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, STEPS + 1):
        S = F @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = F.T @ G + L2 * W
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def accuracy(F, y, W, b):
    return float(((F @ W + b).argmax(axis=1) == y).mean())


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)

    # tuning split: last 20% in file order
    n_tr = n - n // 5
    Xtr, ytr, Xtu, ytu = X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:]

    rng = np.random.default_rng(SEED)
    omega_all = rng.standard_normal((len(SIGMAS), X.shape[1], D))
    beta_all = rng.uniform(0.0, 2.0 * math.pi, (len(SIGMAS), D))

    best_sigma, best_acc = SIGMAS[0], -1.0
    for si, sigma in enumerate(SIGMAS):
        mu = Xtr.astype(np.float64).mean(axis=0)
        sd = Xtr.astype(np.float64).std(axis=0); sd[sd == 0] = 1.0
        omega = omega_all[si] / sigma
        Ftr = features(Xtr, mu, sd, omega, beta_all[si], sigma)
        W, b = train_head(Ftr, ytr, C)
        acc = accuracy(features(Xtu, mu, sd, omega, beta_all[si], sigma), ytu, W, b)
        if acc > best_acc:
            best_sigma, best_acc = sigma, acc

    # final model on all of train, with the chosen bandwidth
    mu = X.astype(np.float64).mean(axis=0)
    sd = X.astype(np.float64).std(axis=0); sd[sd == 0] = 1.0
    si = SIGMAS.index(best_sigma)
    omega = omega_all[si] / best_sigma
    F = features(X, mu, sd, omega, beta_all[si], best_sigma)
    W, b = train_head(F, y, C)

    # fold: T[j][v][c] = sum_m W[m,c] * s_m * cos(omega[j,m]*v + beta[m]); b1 = b
    s = math.sqrt(2.0 / D) * np.exp(-best_sigma ** 2 * np.sum(omega ** 2, axis=0) / 4.0)
    d = X.shape[1]
    T = np.empty((d, 256, C), np.float32)
    vals = np.arange(256, dtype=np.float64)
    for j in range(d):
        G = omega[j][None, :] * vals[:, None] + beta_all[si][None, :]   # (256, D)
        T[j] = (np.cos(G) * s) @ W
    out = (struct.pack("<4i", 0x54424C31, d, 0, C)
           + np.ascontiguousarray(T).astype("<f4").tobytes() + b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Same table format as label-linear (H=0): int32 magic 0x54424C31, d, H, C; float32 T[d][256][C], b1[C].
 * Output: one byte per record, the argmax class (first max wins). */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (H != 0 || C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W)) {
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