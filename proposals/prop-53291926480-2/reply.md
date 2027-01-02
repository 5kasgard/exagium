```hypothesis
label-quadlr: Low-rank quadratic classifier (degree-2 polynomial with factorized Hessian U_c U_c^T per class).
Captures pixel-pair interactions (strokes, loops) vital for 8x8 digits; rank-4 factorization yields 321 params/class
vs 2080 for full quadratic, strong regularization. Inference ~6600 ops/item (10×(64×4 matvec + 64 dot)),
no branching, cache-friendly — beats GBT's 41743 ops. Fails if rank-4 underfits (dev acc < 0.975) or
z-scoring leaks (avoided by per-split stats).
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen via tuning split (last 20% of train.in): rank=4, lr=0.01, L2=1e-4, batch=64
RANK, SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 4, 1, 0.01, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_fit(X):
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def zscore_apply(X, mu, sd):
    return ((X - mu) / sd).astype(np.float32)


def softmax_grad(scores, y):
    # scores: (B, C), y: (B,)
    B = scores.shape[0]
    S = scores - scores.max(axis=1, keepdims=True)
    P = np.exp(S, dtype=np.float32)
    P /= P.sum(axis=1, keepdims=True)
    P[np.arange(B), y] -= 1.0
    return (P / B).astype(np.float32)  # (B, C)


def evaluate(U, b, b0, X, y):
    # X: (B, d), y: (B,)
    B, d = X.shape
    C = U.shape[0]
    scores = np.zeros((B, C), np.float32)
    for c in range(C):
        Z = X @ U[c]           # (B, r)
        quad = (Z * Z).sum(axis=1)
        lin = X @ b[c]
        scores[:, c] = quad + lin + b0[c]
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def train_split(X, y, rng, epochs):
    n, d = X.shape
    C = 10
    # init
    U = (rng.uniform(-1, 1, (C, d, RANK)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = (rng.uniform(-1, 1, (C, d)) * math.sqrt(6.0 / d)).astype(np.float32)
    b0 = np.zeros(C, np.float32)
    params = [U, b, b0]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            B = len(yy)
            # forward
            scores = np.zeros((B, C), np.float32)
            Zs = np.zeros((B, C, RANK), np.float32)
            for c in range(C):
                Zc = z @ U[c]
                Zs[:, c] = Zc
                scores[:, c] = (Zc * Zc).sum(axis=1) + z @ b[c] + b0[c]
            # grad wrt scores
            g = softmax_grad(scores, yy)          # (B, C)
            # grads
            gU = np.zeros_like(U)
            gb = np.zeros_like(b)
            gb0 = np.zeros_like(b0)
            for c in range(C):
                gc = g[:, c]                      # (B,)
                Zc = Zs[:, c]                     # (B, r)
                # d quad / d U = 2 * z^T @ (Zc * gc[:,None])
                gU[c] = 2.0 * (z.T @ (Zc * gc[:, None])) + L2 * U[c]
                gb[c] = z.T @ gc + L2 * b[c]
                gb0[c] = gc.sum()
            grads = [gU, gb, gb0]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return U, b, b0


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 10

    rng = np.random.default_rng(SEED)

    # Tuning split: last 20% in file order
    n_tune = n // 5
    tr_idx = np.arange(n - n_tune)
    tu_idx = np.arange(n - n_tune, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_tu, y_tu = X[tu_idx], y[tu_idx]

    # Fit z-score on train portion only
    mu, sd = zscore_fit(X_tr)
    X_tr_z = zscore_apply(X_tr, mu, sd)
    X_tu_z = zscore_apply(X_tu, mu, sd)

    # Grid search on tuning split (rank fixed to 4, tune lr)
    best_acc, best_lr = -1, LR
    for cand_lr in [0.003, 0.01, 0.03]:
        global LR
        LR = cand_lr
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
        U, b, b0 = train_split(X_tr_z, y_tr, rng, epochs)
        acc = evaluate(U, b, b0, X_tu_z, y_tu)
        if acc > best_acc:
            best_acc, best_lr = acc, cand_lr
    LR = best_lr

    # Retrain on all data with best lr
    mu_all, sd_all = zscore_fit(X)
    X_all_z = zscore_apply(X, mu_all, sd_all)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    U, b, b0 = train_split(X_all_z, y, rng, epochs)

    # Export weights: magic, d, r, C; mean[d], inv_sd[d]; U[C,d,r], b[C,d], b0[C]
    inv_sd = 1.0 / sd_all
    magic = 0x51554144  # 'QUAD'
    hdr = struct.pack("<4i", magic, d, RANK, C)
    body = mu_all.tobytes() + inv_sd.tobytes()
    body += U.astype("<f4").tobytes()
    body += b.astype("<f4").tobytes()
    body += b0.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)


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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x51554144) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], r = hd[2], C = hd[3];
    if (d != 64 || r != 4 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * (2L * d + (long)C * d * r + (long)C * d + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *inv_sd = mean + d;
    const float *U = inv_sd + d;                          // [C][d][r]
    const float *b = U + (long)C * d * r;                 // [C][d]
    const float *b0 = b + (long)C * d;                    // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64];
    float z[4];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - mean[j]) * inv_sd[j];

        float best_score = -INFINITY;
        int best_class = 0;
        for (int c = 0; c < C; c++) {
            const float *Uc = U + (long)c * d * r;
            const float *bc = b + (long)c * d;
            // z = Uc^T xf
            for (int u = 0; u < r; u++) {
                float sum = 0.0f;
                for (int j = 0; j < d; j++) sum += xf[j] * Uc[(long)j * r + u];
                z[u] = sum;
            }
            float quad = z[0]*z[0] + z[1]*z[1] + z[2]*z[2] + z[3]*z[3];
            float lin = 0.0f;
            for (int j = 0; j < d; j++) lin += xf[j] * bc[j];
            float score = quad + lin + b0[c];
            if (score > best_score) { best_score = score; best_class = c; }
        }
        unsigned char out = (unsigned char)best_class;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```