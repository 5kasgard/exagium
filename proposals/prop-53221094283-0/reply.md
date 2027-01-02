```hypothesis
Family: label-rff (Random Fourier Features for RBF kernel approximation). The 64 ordinal pixel features (0–16) benefit from an RBF kernel; RFF gives an explicit low-dimensional feature map (D=512) enabling a fast linear classifier. Bandwidth γ and ridge λ are chosen on the 20% tuning split (last 20% of train.in), then the model is retrained on all data. Expected: dev accuracy >0.979 (beating label-gbdt) at ~40k instructions/item. Failure mode: if best tuned accuracy ≤0.979 or inference cost exceeds label-gbdt.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid
D = 512                 # number of random Fourier features
GAMMAS = [0.1, 0.5, 1.0, 2.0, 5.0]
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1]
SEED = 1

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
    n, d = X.shape

    # Split: last 20% for tuning
    n_val = n // 5
    n_tr = n - n_val
    X_tr, X_val = X[:n_tr], X[n_tr:]
    y_tr, y_val = y[:n_tr], y[n_tr:]

    # Normalization stats on training portion only (for tuning)
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X_):
        return ((X_.astype(np.float32) - mu) / sd).astype(np.float32)

    X_tr_n = normalize(X_tr)
    X_val_n = normalize(X_val)

    # One-hot labels
    Y_tr = np.zeros((n_tr, C), np.float32)
    Y_tr[np.arange(n_tr), y_tr] = 1.0
    Y_val = np.zeros((n_val, C), np.float32)
    Y_val[np.arange(n_val), y_val] = 1.0

    best_acc = -1.0
    best_gamma_idx = 0
    best_lambda_idx = 0

    for gi, gamma in enumerate(GAMMAS):
        # Deterministic projection per gamma
        rng = np.random.default_rng(1000 + gi)
        Omega = rng.normal(0.0, math.sqrt(gamma), size=(d, D)).astype(np.float32)
        bias = rng.uniform(0.0, 2.0 * math.pi, size=D).astype(np.float32)

        # Compute RFF features: sqrt(2/D) * cos(X @ Omega + bias)
        scale = math.sqrt(2.0 / D)
        Phi_tr = np.cos(X_tr_n @ Omega + bias) * scale
        Phi_val = np.cos(X_val_n @ Omega + bias) * scale

        # Augment with bias column (not regularized)
        Phi_tr_aug = np.hstack([Phi_tr, np.ones((n_tr, 1), np.float32)])
        Phi_val_aug = np.hstack([Phi_val, np.ones((n_val, 1), np.float32)])
        D_aug = D + 1

        for li, lam in enumerate(LAMBDAS):
            # Ridge regression: (Phi^T Phi + lambda I) W = Phi^T Y  (bias not regularized)
            A = Phi_tr_aug.T @ Phi_tr_aug
            A[:-1, :-1] += lam * np.eye(D, dtype=np.float32)
            B = Phi_tr_aug.T @ Y_tr

            # Solve via Cholesky
            try:
                L = np.linalg.cholesky(A)
                W = np.linalg.solve(L.T, np.linalg.solve(L, B))
            except np.linalg.LinAlgError:
                continue

            # Predict on validation
            scores = Phi_val_aug @ W
            pred = scores.argmax(axis=1)
            acc = (pred == y_val).mean()

            if acc > best_acc:
                best_acc = acc
                best_gamma_idx = gi
                best_lambda_idx = li

    # Retrain on full dataset with best hyperparameters
    mu_full = X.mean(axis=0).astype(np.float32)
    sd_full = X.std(axis=0).astype(np.float32)
    sd_full[sd_full == 0] = 1.0
    X_full_n = ((X.astype(np.float32) - mu_full) / sd_full).astype(np.float32)

    rng = np.random.default_rng(1000 + best_gamma_idx)
    Omega = rng.normal(0.0, math.sqrt(GAMMAS[best_gamma_idx]), size=(d, D)).astype(np.float32)
    bias = rng.uniform(0.0, 2.0 * math.pi, size=D).astype(np.float32)

    scale = math.sqrt(2.0 / D)
    Phi_full = np.cos(X_full_n @ Omega + bias) * scale
    Phi_full_aug = np.hstack([Phi_full, np.ones((n, 1), np.float32)])

    Y_full = np.zeros((n, C), np.float32)
    Y_full[np.arange(n), y] = 1.0

    lam = LAMBDAS[best_lambda_idx]
    A = Phi_full_aug.T @ Phi_full_aug
    A[:-1, :-1] += lam * np.eye(D, dtype=np.float32)
    B = Phi_full_aug.T @ Y_full
    L = np.linalg.cholesky(A)
    W = np.linalg.solve(L.T, np.linalg.solve(L, B))  # (D+1) x C

    # Save weights: magic, d, D, C, mu[d], sd[d], Omega[d*D], bias[D], W[(D+1)*C]
    magic = 0x52464631  # 'RFF1'
    hdr = struct.pack("<4i", magic, d, D, C)
    out = bytearray()
    out += hdr
    out += mu_full.astype("<f4").tobytes()
    out += sd_full.astype("<f4").tobytes()
    out += Omega.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int D_aug = D + 1;
    long expected = 16L + 4L * d + 4L * d + 4L * d * D + 4L * D + 4L * D_aug * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *Omega = sd + d;
    const float *bias = Omega + (long)d * D;
    const float *W = bias + D;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * D_aug);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // Phi = cos(xn @ Omega + bias) * sqrt(2/D)
        float scale = sqrtf(2.0f / D);
        for (int u = 0; u < D; u++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += xn[j] * Omega[(long)j * D + u];
            phi[u] = cosf(sum + bias[u]) * scale;
        }
        phi[D] = 1.0f;  // bias feature

        // Scores = phi @ W
        float best_score = -1e30f;
        unsigned char best_cls = 0;
        for (int c = 0; c < C; c++) {
            float score = 0.0f;
            for (int u = 0; u < D_aug; u++) score += phi[u] * W[(long)u * C + c];
            if (score > best_score) { best_score = score; best_cls = (unsigned char)c; }
        }
        put_rec(stdout, &best_cls, 1);
    }
    return 0;
}
```