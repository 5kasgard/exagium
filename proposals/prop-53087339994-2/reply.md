```hypothesis
Family: label-rff (Random Fourier Features for RBF kernel).
Why: Optdigits pixels are ordinal 0..16; an RBF kernel captures nonlinear similarities well. RFF approximates the kernel with a linear model on random cosine features, giving SVM-like accuracy with fast inference (O(d*D + D*C)).
Failure mode: If the best dev accuracy is ≤0.9791 (gbdt) or instructions/item exceed 41743, the family does not improve the frontier.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameter search space (tuned on last 20% of train.in)
D_CANDIDATES = [64, 128, 256]
GAMMA_CANDIDATES = [0.01, 0.1, 1.0]  # RBF bandwidth
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]

    # Per-pixel normalization (ordinal)
    mu = X.mean(axis=0).astype(np.float32)
    sigma = X.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    X_norm = (X - mu) / sigma  # float64 for training stability

    # Tuning split: last 20% in file order
    split = int(0.8 * n)
    X_train, X_tune = X_norm[:split], X_norm[split:]
    y_train, y_tune = y[:split], y[split:]

    best_acc = -1.0
    best_D = best_gamma = None
    best_R = best_b = None

    rng = np.random.default_rng(SEED)

    for D in D_CANDIDATES:
        for gamma in GAMMA_CANDIDATES:
            # Deterministic random features per (D, gamma)
            seed_val = hash((D, gamma)) & 0xFFFFFFFF
            cand_rng = np.random.default_rng(seed_val)
            # RBF: w ~ N(0, 2*gamma), b ~ Uniform(0, 2π)
            R = cand_rng.normal(0, math.sqrt(2 * gamma), size=(d, D)).astype(np.float32)
            b = cand_rng.uniform(0, 2 * math.pi, size=D).astype(np.float32)

            def compute_phi(Xn):
                u = Xn @ R + b
                return (np.cos(u) * math.sqrt(2.0 / D)).astype(np.float32)

            phi_train = compute_phi(X_train)
            phi_tune = compute_phi(X_tune)

            # Train linear softmax on phi_train
            n_tr, D_phi = phi_train.shape
            W = (rng.uniform(-1, 1, (D_phi, C)) * math.sqrt(6.0 / D_phi)).astype(np.float32)
            b2 = np.zeros(C, np.float32)
            params = [W, b2]
            state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
            t = 0
            for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))):
                order = rng.permutation(n_tr)
                for s in range(0, n_tr, BATCH):
                    idx = order[s:s + BATCH]
                    phi_batch, yy = phi_train[idx], y_train[idx]
                    S = phi_batch @ W + b2
                    S -= S.max(axis=1, keepdims=True)
                    P = np.exp(S)
                    P /= P.sum(axis=1, keepdims=True)
                    P[np.arange(len(yy)), yy] -= 1.0
                    g = (P / len(yy)).astype(np.float32)
                    grad_W = phi_batch.T @ g + L2 * W
                    grad_b2 = g.sum(0)
                    grads = [grad_W, grad_b2]
                    t += 1
                    for i, (p, gr) in enumerate(zip(params, grads)):
                        m, v = state[i]
                        m *= 0.9; m += 0.1 * gr
                        v *= 0.999; v += 0.001 * gr * gr
                        p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

            # Evaluate on tuning set
            S_tune = phi_tune @ W + b2
            acc = (S_tune.argmax(axis=1) == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_D, best_gamma = D, gamma
                best_R, best_b = R, b

    # Retrain on full data with best hyperparameters
    D, gamma = best_D, best_gamma
    R, b = best_R, best_b
    phi_full = (np.cos(X_norm @ R + b) * math.sqrt(2.0 / D)).astype(np.float32)

    rng_full = np.random.default_rng(SEED)
    W = (rng_full.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng_full.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi_batch, yy = phi_full[idx], y[idx]
            S = phi_batch @ W + b2
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_W = phi_batch.T @ g + L2 * W
            grad_b2 = g.sum(0)
            grads = [grad_W, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights.bin: magic, d, D, C, mu[d], sigma[d], R[d*D], b[D], W[D*C], b2[C]
    magic = 0x52464631  # "RFF1"
    out = struct.pack("<4i", magic, d, D, C)
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    out += R.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Random Fourier Features (RBF kernel) for label tasks: ./infer weights.bin in.rec N */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }

    long expected = 16L
        + 4L * d * 2                 /* mu, sigma */
        + 4L * d * D                 /* R */
        + 4L * D                     /* b */
        + 4L * D * C                 /* W */
        + 4L * C;                    /* b2 */
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *mu = p; p += d;
    const float *sigma = p; p += d;
    const float *R = p; p += (long)d * D;
    const float *b = p; p += D;
    const float *W = p; p += (long)D * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *u = malloc(sizeof(float) * D);
    float *phi = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);
    float scale = sqrtf(2.0f / D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize and compute u = x_norm @ R + b */
        for (int j = 0; j < D; j++) u[j] = b[j];
        for (int j = 0; j < d; j++) {
            float xn = (xi[j] - mu[j]) / sigma[j];
            const float *Rj = R + (long)j * D;
            for (int kk = 0; kk < D; kk++) u[kk] += xn * Rj[kk];
        }

        /* phi = cos(u) * scale */
        for (int j = 0; j < D; j++) phi[j] = cosf(u[j]) * scale;

        /* scores = phi @ W + b2 */
        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int j = 0; j < D; j++) {
            float phij = phi[j];
            const float *Wj = W + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += phij * Wj[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```