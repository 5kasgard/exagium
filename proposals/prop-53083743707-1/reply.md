```hypothesis
Family: label-conv1d — a tiny 1D CNN with shared byte embeddings, kernel=3, 16 filters, ReLU, global max-pool, and a 2-class linear head.
Why: Anomalies (spike, level shift, frequency change) are local or global temporal patterns; weight-sharing across time captures them better than per-position linear models.
Failure: Dev accuracy ≤ label-linear baseline or inference cost per item > 2× label-linear.
```
```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: shared byte embedding (256 x E) -> Conv1d(K, E, F) + ReLU -> GlobalMaxPool -> Linear(F, C).
Hyper-parameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed architecture hyper-parameters (tuned on tuning split)
E = 8          # embedding dim
K = 3          # kernel size
F = 16         # number of filters
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS_FULL = 50
EPOCHS_TUNE = 20
L2 = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(rng, d, C):
    # embedding: 256 x E
    emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    # conv weight: K x E x F
    Wc = rng.normal(0, math.sqrt(2.0 / (K * E)), (K, E, F)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    # linear: F x C
    Wl = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    bl = np.zeros(C, np.float32)
    return [emb, Wc, bc, Wl, bl]

def forward(params, X, training=True):
    """X: (N, d) uint8 -> logits (N, C), and cache for backward."""
    emb, Wc, bc, Wl, bl = params
    N, d = X.shape
    # Embedding lookup: (N, d, E)
    X_emb = emb[X]                       # (N, d, E)
    # Conv1d: valid padding, stride 1 -> (N, d-K+1, F)
    conv_out = np.zeros((N, d - K + 1, F), np.float32)
    for i in range(d - K + 1):
        window = X_emb[:, i:i+K, :]      # (N, K, E)
        # einsum: nke, kef -> nf
        conv_out[:, i, :] = np.einsum('nke,kef->nf', window, Wc) + bc
    # ReLU
    relu_out = np.maximum(conv_out, 0)
    # Global max pool over time -> (N, F)
    pooled = relu_out.max(axis=1)
    # Linear
    logits = pooled @ Wl + bl
    cache = (X_emb, conv_out, relu_out, pooled)
    return logits, cache

def loss_grad(logits, y):
    """Cross-entropy gradient w.r.t logits."""
    N = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def backward(params, cache, grad_logits, X, y):
    emb, Wc, bc, Wl, bl = params
    X_emb, conv_out, relu_out, pooled = cache
    N, d = X.shape
    # Linear grad
    grad_Wl = pooled.T @ grad_logits          # (F, C)
    grad_bl = grad_logits.sum(axis=0)         # (C,)
    grad_pooled = grad_logits @ Wl.T          # (N, F)
    # Max-pool grad: route gradient to max positions
    grad_relu = np.zeros_like(relu_out)       # (N, d-K+1, F)
    max_mask = (relu_out == pooled[:, None, :])  # (N, d-K+1, F)
    # For each filter, there may be multiple max positions; split gradient equally
    count = max_mask.sum(axis=1, keepdims=True)  # (N, 1, F)
    grad_relu[max_mask] = (grad_pooled[:, None, :] / count)[max_mask]
    # ReLU grad
    grad_conv = grad_relu * (conv_out > 0)
    # Conv grad
    grad_Wc = np.zeros_like(Wc)
    grad_bc = grad_conv.sum(axis=(0, 1))
    grad_X_emb = np.zeros_like(X_emb)
    for i in range(d - K + 1):
        window = X_emb[:, i:i+K, :]           # (N, K, E)
        g = grad_conv[:, i, :]                # (N, F)
        # grad_Wc: (K, E, F) += einsum('nk,nf->kef', window, g) but window is (N,K,E)
        # Actually: grad_Wc[k, e, f] += sum_n window[n, k, e] * g[n, f]
        grad_Wc += np.einsum('nke,nf->kef', window, g)
        # grad_X_emb: (N, K, E) += einsum('nf,kef->nke', g, Wc)
        grad_X_emb[:, i:i+K, :] += np.einsum('nf,kef->nke', g, Wc)
    # Embedding grad: accumulate over positions
    grad_emb = np.zeros_like(emb)
    np.add.at(grad_emb, X, grad_X_emb)
    # L2 regularization
    grad_emb += L2 * emb
    grad_Wc += L2 * Wc
    grad_Wl += L2 * Wl
    return [grad_emb, grad_Wc, grad_bc, grad_Wl, grad_bl]

def adam_step(params, grads, state, t, lr):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_loop(X_tr, y_tr, X_val, y_val, params, epochs, lr, batch, rng, verbose=False):
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = len(X_tr)
    t = 0
    best_val = -1
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = forward(params, xb)
            g = loss_grad(logits, yb)
            grads = backward(params, cache, g, xb, yb)
            t += 1
            adam_step(params, grads, state, t, lr)
        if X_val is not None:
            val_logits, _ = forward(params, X_val, training=False)
            val_acc = accuracy(val_logits, y_val)
            if val_acc > best_val:
                best_val = val_acc
                best_params = [p.copy() for p in params]
            if verbose:
                tr_acc = accuracy(logits, yb)
                print(f"epoch {ep+1}: train_acc={tr_acc:.4f}, val_acc={val_acc:.4f}", file=sys.stderr)
    if best_params is not None:
        for p, bp in zip(params, best_params):
            p[:] = bp
    return params

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # Split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    # Hyper-parameter search on tuning split (small grid)
    configs = [
        {"E": 8, "F": 16, "lr": 1e-3},
        {"E": 8, "F": 32, "lr": 1e-3},
        {"E": 16, "F": 16, "lr": 1e-3},
        {"E": 16, "F": 32, "lr": 1e-3},
    ]
    best_cfg = None
    best_val_acc = -1
    for cfg in configs:
        global E, F
        E, F = cfg["E"], cfg["F"]
        params = init_params(rng, d, C)
        train_loop(X_tr, y_tr, X_val, y_val, params, EPOCHS_TUNE, cfg["lr"], BATCH, rng)
        val_logits, _ = forward(params, X_val, training=False)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_cfg = cfg
            best_params = [p.copy() for p in params]
        print(f"cfg {cfg}: val_acc={val_acc:.4f}", file=sys.stderr)
    # Retrain best config on full training set
    E, F = best_cfg["E"], best_cfg["F"]
    params = init_params(rng, d, C)
    for i, p in enumerate(best_params):
        params[i][:] = p
    train_loop(X, y, None, None, params, EPOCHS_FULL, best_cfg["lr"], BATCH, rng, verbose=True)
    # Write weights.bin
    emb, Wc, bc, Wl, bl = params
    # Magic: 0x434E5631 (CNV1)
    magic = 0x434E5631
    header = struct.pack("<6i", magic, d, E, K, F, C)
    # Flatten in order: emb (256*E), Wc (K*E*F), bc (F), Wl (F*C), bl (C)
    flat = np.concatenate([
        emb.ravel(),
        Wc.ravel(),
        bc.ravel(),
        Wl.ravel(),
        bl.ravel()
    ]).astype("<f4")
    open(sys.argv[4], "wb").write(header + flat.tobytes())

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E5631, d, E, K, F, C
 *   float32 emb[256*E], Wc[K*E*F], bc[F], Wl[F*C], bl[C] */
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E <= 0 || F <= 0 || K <= 0 || K > d) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long total_floats = 256L * E + (long)K * E * F + F + (long)F * C + C;
    if (nw != 24 + total_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 6);
    const float *Wc = emb + 256 * E;
    const float *bc = Wc + K * E * F;
    const float *Wl = bc + F;
    const float *bl = Wl + F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *X_emb = malloc(sizeof(float) * d * E);
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* Embedding lookup */
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            memcpy(X_emb + t * E, e, E * sizeof(float));
        }
        /* Conv1d + ReLU */
        int T = d - K + 1;
        for (int t = 0; t < T; t++) {
            for (int f = 0; f < F; f++) {
                float acc = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = Wc + (kk * E + 0) * F + f;
                    const float *xw = X_emb + (t + kk) * E;
                    for (int e = 0; e < E; e++) acc += xw[e] * w[e * F];
                }
                conv_out[t * F + f] = acc > 0 ? acc : 0;
            }
        }
        /* Global max pool */
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int t = 1; t < T; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }
        /* Linear */
        for (int c = 0; c < C; c++) {
            float acc = bl[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * Wl[f * C + c];
            logits[c] = acc;
        }
        /* Argmax */
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```