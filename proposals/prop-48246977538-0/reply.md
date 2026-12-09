```hypothesis
Family: label-poly2 (degree-2 polynomial expansion + linear model).
Why: The 8x8 optdigits pixels have strong local correlations; pairwise products capture 2nd-order interactions (e.g., strokes, loops) that a linear model misses, while staying far cheaper than trees or MLPs. The expansion yields 2145 features (1 bias + 64 linear + 2080 quadratic), still small enough for fast inference (~10k ops/item) and quick training.
Failure signal: If dev accuracy does not exceed label-linear's 0.9613, the interactions are not helping (likely due to overfitting or insufficient regularization).
```
```python
"""label-poly2: degree-2 polynomial expansion + linear classifier.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train (tuning split), then retrained on all."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split
GRID = [
    {"lr": 3e-3, "l2": 1e-4},
    {"lr": 1e-3, "l2": 1e-4},
    {"lr": 3e-3, "l2": 1e-3},
    {"lr": 1e-3, "l2": 1e-3},
]
SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x504F4C32  # "POL2"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def expand(X, d):
    """X: (n, d) float32 in [0,1]. Returns Phi: (n, D) with D = 1 + d + d*(d+1)//2."""
    n = X.shape[0]
    D = 1 + d + d * (d + 1) // 2
    Phi = np.empty((n, D), dtype=np.float32)
    Phi[:, 0] = 1.0  # bias
    Phi[:, 1:1+d] = X
    idx = 1 + d
    for i in range(d):
        for j in range(i, d):
            Phi[:, idx] = X[:, i] * X[:, j]
            idx += 1
    return Phi

def train_linear(Phi, y, C, lr, l2, rng, max_epochs, batch, samples):
    n, D = Phi.shape
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    t = 0
    epochs = min(max_epochs, math.ceil(samples / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            z = Phi[idx]
            yy = y[idx]
            # forward
            logits = z @ W
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            P = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient
            P[np.arange(len(yy)), yy] -= 1.0
            P /= len(yy)
            grad = z.T @ P + l2 * W
            # Adam update
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W

def accuracy(Phi, y, W):
    pred = (Phi @ W).argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # scale to [0,1]
    X = X.astype(np.float32) / 16.0

    # tuning split: last 20% in file order
    n = X.shape[0]
    tune_size = n // 5
    train_end = n - tune_size
    X_tr, X_te = X[:train_end], X[train_end:]
    y_tr, y_te = y[:train_end], y[train_end:]

    Phi_tr = expand(X_tr, d)
    Phi_te = expand(X_te, d)

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_W = None
    best_hp = None

    for hp in GRID:
        W = train_linear(Phi_tr, y_tr, C, hp["lr"], hp["l2"], rng, MAX_EPOCHS, BATCH, SAMPLES)
        acc = accuracy(Phi_te, y_te, W)
        if acc > best_acc:
            best_acc = acc
            best_W = W.copy()
            best_hp = hp

    # retrain on all data with best hyperparameters
    Phi_all = expand(X, d)
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    final_W = train_linear(Phi_all, y, C, best_hp["lr"], best_hp["l2"], rng, MAX_EPOCHS, BATCH, SAMPLES)

    D = final_W.shape[0]
    out = struct.pack("<4i", MAGIC, d, C, D) + final_W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts 0..16). Output: one byte class index.
 * Weights format: magic(0x504F4C32), d, C, D, then W[D*C] row-major float32. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], D = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L * D * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *W = (const float *)(hd + 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(D * sizeof(float));
    float *score = malloc(C * sizeof(float));
    const float inv16 = 1.0f / 16.0f;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // expand: phi[0]=1, phi[1..d]=x/16, phi[1+d..]=pairwise products
        phi[0] = 1.0f;
        for (int j = 0; j < d; j++) phi[1 + j] = xi[j] * inv16;
        int idx = 1 + d;
        for (int u = 0; u < d; u++) {
            float xu = xi[u] * inv16;
            for (int v = u; v < d; v++) {
                phi[idx++] = xu * (xi[v] * inv16);
            }
        }

        // scores = phi^T W  (W is D x C row-major)
        for (int c = 0; c < C; c++) score[c] = 0.0f;
        for (int k = 0; k < D; k++) {
            float phik = phi[k];
            const float *wk = W + (long)k * C;
            for (int c = 0; c < C; c++) score[c] += phik * wk[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```