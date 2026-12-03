```hypothesis
Family: label-rff (Random Fourier Features approximating an RBF kernel).  
Why: Optdigits is a classic non-linear problem where RBF-kernel SVMs excel. RFF provides an explicit, low-dimensional feature map (cosine of random projections) that enables fast linear training and inference while capturing non-linearities. With tuned bandwidth (gamma) and feature count (D) on the tuning split, it should surpass label-linear's 0.9613 dev accuracy.  
Failure signal: Dev accuracy ≤ 0.9613 or inference cost >2× label-linear without accuracy gain.
```

```python
"""label-rff: Random Fourier Features for RBF-kernel approximation on fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Hyperparameters (gamma, D, L2) chosen on last 20% of train.in (tuning split), then retrained on all train.
Weights format (little-endian):
  uint32 magic=0x52464631, d, D, C
  float32 mean[d], std[d]
  float32 W_rff[D][d], b_rff[D]
  float32 W_out[D][C], b_out[C]
"""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2_GRID = 3e-3, [1e-4, 1e-3, 1e-2]
D_GRID = [64, 128, 256]
GAMMA_GRID = [0.01, 0.1, 1.0, 10.0]
BATCH, SAMPLES, MAX_EPOCHS = 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def zscore_fit(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return mu, sd

def zscore_apply(X, mu, sd):
    return (X - mu) / sd

def rff_map(Z, W, b, D):
    # Z: (n, d), W: (D, d), b: (D,) -> (n, D) cos features scaled by sqrt(2/D)
    return np.cos(Z @ W.T + b) * np.sqrt(2.0 / D)

def train_linear(Z, y, C, L2, epochs, batch, rng):
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # Split: last 20% for tuning
    split = int(n * 0.8)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)  # shuffle once for tuning split selection? But card says "in file order". So we must not shuffle.
    # The card: "tuning split only (last 20% of train.in in file order)". So we take the last 20% in original order.
    # Our records are in file order because we read sequentially. So:
    train_idx = np.arange(split)
    tune_idx = np.arange(split, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # Normalize on train portion
    mu, sd = zscore_fit(X_train.astype(np.float64))
    Z_train = zscore_apply(X_train.astype(np.float64), mu, sd).astype(np.float32)
    Z_tune = zscore_apply(X_tune.astype(np.float64), mu, sd).astype(np.float32)

    best_acc = -1.0
    best_cfg = None
    best_W_out = best_b_out = best_W_rff = best_b_rff = None

    for D in D_GRID:
        for gamma in GAMMA_GRID:
            # Generate random Fourier weights (fixed seed per config for reproducibility)
            rff_rng = np.random.default_rng(SEED + D * 1000 + int(gamma * 1000))
            W_rff = rff_rng.normal(0, np.sqrt(2 * gamma), (D, d)).astype(np.float32)
            b_rff = rff_rng.uniform(0, 2 * np.pi, D).astype(np.float32)

            Phi_train = rff_map(Z_train, W_rff, b_rff, D)
            Phi_tune = rff_map(Z_tune, W_rff, b_rff, D)

            for L2 in L2_GRID:
                epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))
                W_out, b_out = train_linear(Phi_train, y_train, C, L2, epochs, BATCH, np.random.default_rng(SEED + 1))
                # Evaluate on tune
                S = Phi_tune @ W_out + b_out
                pred = S.argmax(axis=1)
                acc = (pred == y_tune).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (D, gamma, L2)
                    best_W_rff, best_b_rff = W_rff.copy(), b_rff.copy()
                    best_W_out, best_b_out = W_out.copy(), b_out.copy()

    print(f"Best config: D={best_cfg[0]}, gamma={best_cfg[1]}, L2={best_cfg[2]}, tune_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best config
    mu_full, sd_full = zscore_fit(X.astype(np.float64))
    Z_full = zscore_apply(X.astype(np.float64), mu_full, sd_full).astype(np.float32)
    Phi_full = rff_map(Z_full, best_W_rff, best_b_rff, best_cfg[0])
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_out, b_out = train_linear(Phi_full, y, C, best_cfg[2], epochs, BATCH, np.random.default_rng(SEED + 1))

    # Pack weights
    magic = 0x52464631  # 'RFF1'
    out = struct.pack("<4I", magic, d, best_cfg[0], C)
    out += mu_full.astype("<f4").tobytes()
    out += sd_full.astype("<f4").tobytes()
    out += best_W_rff.astype("<f4").tobytes()
    out += best_b_rff.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class index.
 * Weights format (little-endian):
 *   uint32 magic=0x52464631, d, D, C
 *   float32 mean[d], std[d]
 *   float32 W_rff[D][d], b_rff[D]
 *   float32 W_out[D][C], b_out[C]
 */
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
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }

    size_t expected = 16
        + (size_t)d * 4 * 2                // mean, std
        + (size_t)D * d * 4                // W_rff
        + (size_t)D * 4                    // b_rff
        + (size_t)D * C * 4                // W_out
        + (size_t)C * 4;                   // b_out
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expected %zu\n", nw, expected); return 3; }

    float *mean = (float *)(wb + 16);
    float *std = mean + d;
    float *W_rff = std + d;
    float *b_rff = W_rff + (size_t)D * d;
    float *W_out = b_rff + D;
    float *b_out = W_out + (size_t)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *znorm = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);
    const float scale = sqrtf(2.0f / D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            znorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Random Fourier features: phi = cos(W_rff * znorm + b_rff) * scale
        for (int u = 0; u < D; u++) {
            float sum = b_rff[u];
            const float *wrow = W_rff + (size_t)u * d;
            for (int j = 0; j < d; j++) {
                sum += wrow[j] * znorm[j];
            }
            phi[u] = cosf(sum) * scale;
        }

        // Output scores
        for (int c = 0; c < C; c++) scores[c] = b_out[c];
        for (int u = 0; u < D; u++) {
            float phiu = phi[u];
            const float *wrow = W_out + (size_t)u * C;
            for (int c = 0; c < C; c++) {
                scores[c] += phiu * wrow[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```