```hypothesis
Family: label-rff (Random Fourier Features classifier).
Why: Optdigits has non-linear decision boundaries; RFF approximates an RBF kernel with a fixed random projection (cos(Wx+b)) followed by a linear layer, adding minimal inference overhead vs. linear.
Failure: If dev accuracy ≤ 0.9613 (label-linear) at comparable or higher Ir/item, the kernel approximation doesn't help or hyperparameter tuning failed.
```
```python
"""label-rff: Random Fourier Features + linear classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes ordinal bytes via z-score, maps to D random Fourier features cos(Wx+b), trains linear readout with Adam.
Hyperparameters (D, gamma) chosen on last 20% of train (tuning split), then retrained on all train.
Weights format: magic 0x52464631, d, D, C; float32 gamma, scale; T[d][256][D], rff_bias[D], V[D][C], linear_bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
D_CANDIDATES = [32, 64, 128, 256]
GAMMA_CANDIDATES = [0.01, 0.1, 1.0, 10.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_encode(X, types):
    """Return (Z, means, stds, enc_tables) where Z is n x d float32, enc_tables[j][v] = (v - mu)/sd."""
    n, d = X.shape
    means = np.zeros(d, np.float64)
    stds = np.ones(d, np.float64)
    tables = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            means[j], stds[j] = mu, sd
            tables.append(((np.arange(256) - mu) / sd).astype(np.float32))
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            means[j], stds[j] = 0.0, 1.0
            tables.append(E)
    Z = np.column_stack([tbl[X[:, j]] for j, tbl in enumerate(tables)]).astype(np.float32)
    return Z, means, stds, tables


def make_rff(d, D, gamma, seed):
    """Return W (D x d), b (D) for RFF: cos(W x + b), W ~ N(0, gamma), b ~ U(0, 2pi)."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, math.sqrt(gamma), size=(D, d)).astype(np.float32)
    b = rng.uniform(0.0, 2 * math.pi, size=D).astype(np.float32)
    return W, b


def apply_rff(Z, W, b, scale):
    """Z: n x d, W: D x d, b: D -> n x D float32."""
    return (np.cos(Z @ W.T + b) * scale).astype(np.float32)


def train_linear(Phi, y, C, rng, epochs, batch, lr, l2):
    """Train linear classifier on Phi (n x D) -> scores = Phi @ V + c, V: D x C, c: C."""
    n, D = Phi.shape
    V = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    c = np.zeros(C, np.float32)
    params = [V, c]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            phi, yy = Phi[idx], y[idx]
            scores = phi @ V + c
            scores -= scores.max(axis=1, keepdims=True)
            P = np.exp(scores)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_V = phi.T @ g + l2 * V
            grad_c = g.sum(0)
            grads = [grad_V, grad_c]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return V, c


def accuracy(Phi, y, V, c):
    scores = Phi @ V + c
    return (scores.argmax(1) == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    # Z-score encoding
    Z, means, stds, _ = zscore_encode(X, types)
    n = Z.shape[0]

    # Tuning split: last 20% in file order
    split = int(n * 0.8)
    Z_tr, Z_te = Z[:split], Z[split:]
    y_tr, y_te = y[:split], y[split:]

    # Grid search on tuning split
    best_acc, best_D, best_gamma = -1.0, D_CANDIDATES[0], GAMMA_CANDIDATES[0]
    rng_master = np.random.default_rng(SEED)
    for D in D_CANDIDATES:
        for gamma in GAMMA_CANDIDATES:
            # Deterministic seed per (D, gamma)
            seed = 1000 * D + int(round(gamma * 100))
            W, b = make_rff(d, D, gamma, seed)
            scale = math.sqrt(2.0 / D)
            Phi_tr = apply_rff(Z_tr, W, b, scale)
            Phi_te = apply_rff(Z_te, W, b, scale)
            rng = np.random.default_rng(SEED)
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(y_tr)))
            V, c = train_linear(Phi_tr, y_tr, C, rng, epochs, BATCH, LR, L2)
            acc = accuracy(Phi_te, y_te, V, c)
            if acc > best_acc:
                best_acc, best_D, best_gamma = acc, D, gamma

    # Retrain on all data with best hyperparameters
    D, gamma = best_D, best_gamma
    seed = 1000 * D + int(round(gamma * 100))
    W, b = make_rff(d, D, gamma, seed)
    scale = math.sqrt(2.0 / D)
    Phi_all = apply_rff(Z, W, b, scale)
    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    V, c = train_linear(Phi_all, y, C, rng, epochs, BATCH, LR, L2)

    # Build per-byte lookup tables T[j][v][k] = W[k, j] / std[j] * v
    # So that for input byte x_j, contribution to feature k is sum_j T[j][x_j][k]
    # Then add rff_bias[k] = b[k] - sum_j W[k, j] * mean[j] / std[j]
    W_scaled = W / stds.astype(np.float32)  # D x d
    rff_bias = b - (W_scaled @ means.astype(np.float32))  # D
    # T: d x 256 x D
    T = np.zeros((d, 256, D), np.float32)
    for j in range(d):
        for v in range(256):
            T[j, v, :] = W_scaled[:, j] * v

    # Flatten T as [d][256][D] contiguous
    T_flat = T.reshape(-1).astype("<f4")
    rff_bias = rff_bias.astype("<f4")
    V = V.astype("<f4")  # D x C
    c = c.astype("<f4")

    # Write weights
    magic = 0x52464631  # 'RFF1'
    hdr = struct.pack("<4i", magic, d, D, C)
    hdr += struct.pack("<2f", gamma, scale)
    out = hdr + T_flat.tobytes() + rff_bias.tobytes() + V.tobytes() + c.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0..9).
 * Weights: magic 0x52464631, d, D, C; float32 gamma, scale; T[d][256][D], rff_bias[D], V[D][C], linear_bias[C]. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x52464631) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d <= 0 || D <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights: dims\n"); return 3; }
    float *pf = (float *)(hd + 4);
    float gamma = pf[0], scale = pf[1];
    const float *T = pf + 2;                     /* d * 256 * D */
    const float *rff_bias = T + (long)d * 256 * D;
    const float *V = rff_bias + D;               /* D * C */
    const float *linear_bias = V + (long)D * C;
    long expected = 24 + 4L * ((long)d * 256 * D + D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * D);
    float *phi = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(acc, rff_bias, D * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *tj = T + ((long)j * 256 + xi[j]) * D;
            for (int kk = 0; kk < D; kk++) acc[kk] += tj[kk];
        }
        for (int kk = 0; kk < D; kk++) phi[kk] = cosf(acc[kk]) * scale;
        memcpy(scores, linear_bias, C * sizeof(float));
        for (int kk = 0; kk < D; kk++) {
            const float *vk = V + (long)kk * C;
            float phik = phi[kk];
            for (int c = 0; c < C; c++) scores[c] += phik * vk[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(acc); free(phi); free(scores);
    return 0;
}
```