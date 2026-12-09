```hypothesis
Factorization Machine (FM) with per-class factors: captures pairwise feature interactions
efficiently via low-rank factorization. Adult has many categorical features where
interactions (e.g., education×occupation) are known to be predictive. FM adds O(d*k)
cost over linear (k=8 → ~10x linear) but should exceed 0.8524 accuracy. If dev accuracy
≤0.8524 or Ir/item >5000, the model does not justify its complexity.
```
```python
import json, math, struct, sys

import numpy as np

# hyperparameter grid searched on the tuning split (last 20% of train.in)
K_GRID = [4, 8]
LR_GRID = [1e-2, 3e-3, 1e-3]
L2_GRID = [1e-4, 1e-3]
SEED = 1
BATCH = 64
MAX_EPOCHS_TUNE = 10
MAX_EPOCHS_FULL = 100
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode(card, X):
    """Return (enc_list, dims) where enc_list[j] is (256, dim_j) lookup for feature j."""
    enc, dims = [], []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
            dims.append(1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            dims.append(len(vals))
    return enc, dims

def build_Z(X, enc, dims):
    """Construct dense design matrix Z (n, D)."""
    parts = [E[X[:, j]] for j, E in enumerate(enc)]
    return np.concatenate(parts, axis=1).astype(np.float32)

def fm_forward(Z, W_lin, W_fac, b, k, C):
    """Z: (n, D), W_lin: (D, C), W_fac: (D, C*k), b: (C,).
    Returns logits (n, C)."""
    n = Z.shape[0]
    lin = Z @ W_lin + b  # (n, C)
    inter = np.zeros((n, C), np.float32)
    for c in range(C):
        Vc = W_fac[:, c*k:(c+1)*k]  # (D, k)
        ZV = Z @ Vc  # (n, k)
        inter[:, c] = 0.5 * ((ZV**2).sum(axis=1) - (Z**2 @ (Vc**2)).sum(axis=1))
    return lin + inter

def fm_backward(Z, y, logits, W_lin, W_fac, k, C, L2):
    """Compute gradients for W_lin, W_fac, b."""
    n = Z.shape[0]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    p[np.arange(n), y] -= 1.0
    p /= n  # (n, C)

    grad_b = p.sum(axis=0)  # (C,)
    grad_W_lin = Z.T @ p + L2 * W_lin  # (D, C)
    grad_W_fac = np.zeros_like(W_fac)  # (D, C*k)

    for c in range(C):
        Vc = W_fac[:, c*k:(c+1)*k]  # (D, k)
        ZV = Z @ Vc  # (n, k)
        # gradient for Vc: sum_n p_{n,c} * ( ZV_n[:,None] * Z_n[None,:] - (Z_n^2)[:,None] * Vc )
        # Vectorized:
        # term1: (p[:,c][:,None] * ZV)[:,:,None] * Z[:,None,:] -> (n, k, D) sum over n -> (k, D)
        # term2: (p[:,c][:,None] * (Z**2))[:,:,None] * Vc[None,:,:] -> (n, k, D) sum over n -> (k, D)
        # We want grad_Vc (D, k) = term1.T - term2.T + L2 * Vc
        pc = p[:, c]  # (n,)
        term1 = (pc[:, None] * ZV).T @ Z  # (k, D)
        term2 = (pc[:, None] * (Z**2)).T @ Vc  # (k, D)
        grad_Vc = (term1 - term2).T + L2 * Vc  # (D, k)
        grad_W_fac[:, c*k:(c+1)*k] = grad_Vc
    return grad_W_lin, grad_W_fac, grad_b

def train_fm(Z, y, k, C, lr, L2, epochs, rng):
    n, D = Z.shape
    W_lin = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    W_fac = (rng.uniform(-1, 1, (D, C*k)) * math.sqrt(6.0 / (D*k))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W_lin, W_fac, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            logits = fm_forward(z, W_lin, W_fac, b, k, C)
            g_W_lin, g_W_fac, g_b = fm_backward(z, yy, logits, W_lin, W_fac, k, C, L2)
            grads = [g_W_lin, g_W_fac, g_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return W_lin, W_fac, b

def eval_acc(Z, y, W_lin, W_fac, b, k, C):
    logits = fm_forward(Z, W_lin, W_fac, b, k, C)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d_orig = card["input"]["bytes"]
    n = X.shape[0]

    # encoding on full training data (for final model) and on train/tune split
    enc_full, dims = encode(card, X)
    D = sum(dims)
    Z_full = build_Z(X, enc_full, dims)

    # split: last 20% for tuning (by file order)
    split = int(0.8 * n)
    X_tr, X_tu = X[:split], X[split:]
    y_tr, y_tu = y[:split], y[split:]
    enc_tr, _ = encode(card, X_tr)
    Z_tr = build_Z(X_tr, enc_tr, dims)
    Z_tu = build_Z(X_tu, enc_tr, dims)  # same encoding

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg = -1, None
    for k in K_GRID:
        for lr in LR_GRID:
            for L2 in L2_GRID:
                W_lin, W_fac, b = train_fm(Z_tr, y_tr, k, C, lr, L2, MAX_EPOCHS_TUNE, rng)
                acc = eval_acc(Z_tu, y_tu, W_lin, W_fac, b, k, C)
                if acc > best_acc:
                    best_acc, best_cfg = acc, (k, lr, L2)
    k, lr, L2 = best_cfg
    print(f"best k={k} lr={lr} L2={L2} tune_acc={best_acc:.4f}", file=sys.stderr)

    # final training on all data
    W_lin, W_fac, b = train_fm(Z_full, y, k, C, lr, L2, MAX_EPOCHS_FULL, rng)

    # build per-original-feature lookup tables T_lin (d_orig, 256, C) and T_fac (d_orig, 256, C*k)
    T_lin = np.zeros((d_orig, 256, C), np.float32)
    T_fac = np.zeros((d_orig, 256, C*k), np.float32)
    off = 0
    for j in range(d_orig):
        dim_j = dims[j]
        T_lin[j] = enc_full[j] @ W_lin[off:off+dim_j]
        T_fac[j] = enc_full[j] @ W_fac[off:off+dim_j]
        off += dim_j

    # write weights: magic, d_orig, D, k, C, then T_lin, T_fac, b
    magic = 0x464D31  # "FM1"
    out = struct.pack("<5i", magic, d_orig, D, k, C)
    out += T_lin.astype("<f4").tobytes()
    out += T_fac.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 20 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d_orig = hd[1], D = hd[2], k = hd[3], C = hd[4];
    if (C < 1 || C > 256 || k < 1 || k > 32 || d_orig != 14) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 20 + 4L * d_orig * 256 * C * (1 + k) + 4L * C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *T_lin = (const float *)(hd + 5);
    const float *T_fac = T_lin + (long)d_orig * 256 * C;
    const float *b = T_fac + (long)d_orig * 256 * C * k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C * k);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t klen; const unsigned char *xi = next_rec(x, nx, &pos, &klen);
        if ((int)klen != d_orig) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, klen, d_orig); return 3; }

        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int c = 0; c < C; c++)
            for (int f = 0; f < k; f++)
                acc[c * k + f] = 0.0f;

        for (int j = 0; j < d_orig; j++) {
            unsigned char v = xi[j];
            const float *lin = T_lin + ((long)j * 256 + v) * C;
            const float *fac = T_fac + ((long)j * 256 + v) * C * k;
            for (int c = 0; c < C; c++) score[c] += lin[c];
            for (int c = 0; c < C; c++)
                for (int f = 0; f < k; f++)
                    acc[c * k + f] += fac[c * k + f];
        }

        for (int c = 0; c < C; c++) {
            float sum = 0.0f, sqsum = 0.0f;
            for (int f = 0; f < k; f++) {
                float val = acc[c * k + f];
                sum += val;
                sqsum += val * val;
            }
            score[c] += 0.5f * (sum * sum - sqsum);
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```