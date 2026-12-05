```hypothesis
Family: label-quad (low-rank quadratic feature expansion). The 8x8 optdigits pixels have strong local correlations that linear models miss; a rank-8 projection followed by elementwise squaring adds 8 quadratic features capturing pairwise interactions at ~2x linear cost. Training uses the tuning split (last 20%) to pick rank r∈{4,8,16}, then retrains on all data. If dev accuracy ≤ label-linear (0.9613), quadratic terms don't help here.
```
```python
"""label-quad: linear + low-rank quadratic (square) features for ordinal byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encodes each ordinal byte as z-score. Learns W_lin[d,C], U[d,r], W_quad[r,C], b[C].
Logits = b + sum_j (z_j * W_lin[j] + z_j * U[j])^2 * W_quad  (actually: (U^T z)^2 elementwise).
Exports per-byte lookup tables: magic 0x51554144, d, r, C; float32 T_lin[d][256][C], b[C], T_proj[d][256][r], W_quad[r][C].
Tunes rank r on last 20% of train (file order), then retrains on all."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
RANK_CANDIDATES = (4, 8, 16)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode(card, X):
    """Return Z (n, d) float32 and encoders list of (256,1) for ordinal."""
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None].astype(np.float32))
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    return Z, enc


def train_one(Z, y, C, r, rng, n_epochs):
    n, d = Z.shape
    # init
    W_lin = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    U = (rng.uniform(-1, 1, (d, r)) * math.sqrt(6.0 / d)).astype(np.float32)
    W_quad = (rng.uniform(-1, 1, (r, C)) * math.sqrt(6.0 / r)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W_lin, U, W_quad, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            lin = z @ W_lin
            proj = z @ U
            quad = (proj * proj) @ W_quad
            logits = lin + quad + b
            g = softmax_grad(logits, yy)
            # gradients
            g_lin = z.T @ g + L2 * W_lin
            g_b = g.sum(0)
            g_quad_w = (proj * proj).T @ g + L2 * W_quad
            # d(quad)/d(proj) = 2 * proj * (g @ W_quad.T)
            g_proj = 2.0 * proj * (g @ W_quad.T)
            g_U = z.T @ g_proj + L2 * U
            grads = [g_lin, g_U, g_quad_w, g_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W_lin, U, W_quad, b


def evaluate(Z, y, W_lin, U, W_quad, b):
    lin = Z @ W_lin
    proj = Z @ U
    quad = (proj * proj) @ W_quad
    logits = lin + quad + b
    pred = logits.argmax(1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Z, enc = encode(card, X)
    n, d = Z.shape

    # tuning split: last 20% in file order
    n_tr = int(0.8 * n)
    Z_tr, y_tr = Z[:n_tr], y[:n_tr]
    Z_va, y_va = Z[n_tr:], y[n_tr:]

    rng = np.random.default_rng(SEED)
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))

    best_r, best_acc = 8, -1.0
    for r in RANK_CANDIDATES:
        W_lin, U, W_quad, b = train_one(Z_tr, y_tr, C, r, rng, n_epochs)
        acc = evaluate(Z_va, y_va, W_lin, U, W_quad, b)
        if acc > best_acc:
            best_acc, best_r = acc, r

    # retrain on all data with best_r
    rng = np.random.default_rng(SEED)
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_lin, U, W_quad, b = train_one(Z, y, C, best_r, rng, n_epochs)

    # build lookup tables
    # T_lin[j][v][c] = enc[j][v] * W_lin[j, c]
    T_lin = np.stack([E @ W_lin[j:j+1] for j, E in enumerate(enc)], axis=0).astype(np.float32)  # d,256,C
    # T_proj[j][v][u] = enc[j][v] * U[j, u]
    T_proj = np.stack([E @ U[j:j+1] for j, E in enumerate(enc)], axis=0).astype(np.float32)    # d,256,r

    magic = 0x51554144  # "QUAD"
    hdr = struct.pack("<4i", magic, d, best_r, C)
    out = hdr
    out += T_lin.tobytes()
    out += b.astype("<f4").tobytes()
    out += T_proj.tobytes()
    out += W_quad.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-quad inference: ./infer weights.bin in.rec N
 * Linear + low-rank quadratic (square) features. See train.py for format. */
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
    if (nw < 16 || hd[0] != 0x51554144) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], r = hd[2], C = hd[3];
    if (C < 1 || C > 256 || r < 1 || r > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)d * 256 * r + (long)r * C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *b = T_lin + (long)d * 256 * C;
    const float *T_proj = b + C;
    const float *W_quad = T_proj + (long)d * 256 * r;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    float *proj = malloc(sizeof(float) * r);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int u = 0; u < r; u++) proj[u] = 0.0f;

        for (int j = 0; j < d; j++) {
            const float *tl = T_lin + ((long)j * 256 + xi[j]) * C;
            const float *tp = T_proj + ((long)j * 256 + xi[j]) * r;
            for (int c = 0; c < C; c++) acc[c] += tl[c];
            for (int u = 0; u < r; u++) proj[u] += tp[u];
        }
        for (int u = 0; u < r; u++) {
            float q = proj[u] * proj[u];
            const float *wq = W_quad + (long)u * C;
            for (int c = 0; c < C; c++) acc[c] += q * wq[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```