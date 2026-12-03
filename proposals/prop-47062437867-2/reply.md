```hypothesis
Family: label-embmlp (embedding MLP). Learns low-dimensional embeddings for categorical features, normalizes ordinal features, then applies a single ReLU hidden layer. Should beat label-linear by capturing categorical similarities and non-linear interactions, while staying faster than label-gbdt due to simple dense layers. Failure: if dev accuracy ≤ 0.8524 or inference cost exceeds label-linear by >2×.
```

```python
"""label-embmlp: Embedding MLP for tabular classification.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.
Architecture: per-feature ordinal z-score or learned embedding (dim E) → concat → ReLU hidden layer (size H) → linear output (C classes).
Optimizer: Adam, cross-entropy, L2 weight decay."""
import json, math, struct, sys
from array import array

import numpy as np

SEED = 1
GRID = {
    'E': [8, 16],
    'H': [32, 64],
    'lr': [3e-3],
    'L2': [1e-4],
    'epochs_grid': 15,
    'epochs_full': 60,
    'batch': 128,
    'patience': 5,
}


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_train_tune(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_size = int(n * tune_frac)
    return X[:-tune_size], y[:-tune_size], X[-tune_size:], y[-tune_size:]


def init_params(rng, d, cat_idx, ord_idx, C, E, H):
    D = len(ord_idx) + len(cat_idx) * E
    # ordinal stats (filled later)
    ord_mean = np.zeros(len(ord_idx), np.float32)
    ord_std = np.ones(len(ord_idx), np.float32)
    # embeddings: list of (256, E) for each categorical feature
    emb = [rng.uniform(-0.1, 0.1, (256, E)).astype(np.float32) for _ in cat_idx]
    # hidden layer
    W1 = rng.uniform(-1, 1, (D, H)).astype(np.float32) * math.sqrt(6.0 / D)
    b1 = np.zeros(H, np.float32)
    # output layer
    W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
    b2 = np.zeros(C, np.float32)
    return ord_mean, ord_std, emb, W1, b1, W2, b2


def forward(X, ord_idx, cat_idx, ord_mean, ord_std, emb, W1, b1, W2, b2):
    """X: (N, d) uint8. Returns logits (N, C), hidden (N, H), concat (N, D)."""
    N, d = X.shape
    parts = []
    # ordinal
    for k, j in enumerate(ord_idx):
        v = X[:, j].astype(np.float32)
        parts.append(((v - ord_mean[k]) / ord_std[k])[:, None])
    # categorical embeddings
    for k, j in enumerate(cat_idx):
        parts.append(emb[k][X[:, j]])
    Z = np.concatenate(parts, axis=1).astype(np.float32)  # (N, D)
    H = Z @ W1 + b1
    np.maximum(H, 0, out=H)
    logits = H @ W2 + b2
    return logits, H, Z


def loss_grad(logits, y, H, Z, W1, W2, L2):
    """Compute gradients for a batch. Returns grads dict and loss."""
    N = logits.shape[0]
    # softmax + cross-entropy gradient
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    probs /= N  # dL/dlogits
    loss = -np.log(np.maximum(probs[np.arange(N), y] + 1.0, 1e-12)).mean()  # approximate
    # output layer grads
    dW2 = H.T @ probs + L2 * W2
    db2 = probs.sum(axis=0)
    dH = probs @ W2.T
    dH[H <= 0] = 0  # ReLU grad
    # hidden layer grads
    dW1 = Z.T @ dH + L2 * W1
    db1 = dH.sum(axis=0)
    dZ = dH @ W1.T
    return {'dW1': dW1, 'db1': db1, 'dW2': dW2, 'db2': db2, 'dZ': dZ}, loss


def adam_step(params, grads, state, lr, t, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m[:] = beta1 * m + (1 - beta1) * g
        v[:] = beta2 * v + (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)


def train_loop(X, y, ord_idx, cat_idx, C, E, H, lr, L2, epochs, batch, rng, params=None):
    """Train on (X,y). If params provided, continue training; else init new.
    Returns (ord_mean, ord_std, emb, W1, b1, W2, b2, best_val_acc)."""
    N, d = X.shape
    if params is None:
        ord_mean, ord_std, emb, W1, b1, W2, b2 = init_params(rng, d, cat_idx, ord_idx, C, E, H)
    else:
        ord_mean, ord_std, emb, W1, b1, W2, b2 = params
    # compute ordinal stats on current training set (for init) or keep existing?
    if params is None:
        for k, j in enumerate(ord_idx):
            v = X[:, j].astype(np.float32)
            ord_mean[k] = v.mean()
            ord_std[k] = v.std() or 1.0
    # Adam state
    param_list = [W1, b1, W2, b2] + emb
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in param_list]
    t = 0
    best_val_acc = -1.0
    for epoch in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, batch):
            idx = order[s:s + batch]
            Xb, yb = X[idx], y[idx]
            logits, H_act, Z = forward(Xb, ord_idx, cat_idx, ord_mean, ord_std, emb, W1, b1, W2, b2)
            grads, _ = loss_grad(logits, yb, H_act, Z, W1, W2, L2)
            # embedding grads from dZ
            dZ = grads.pop('dZ')
            off = 0
            for k in range(len(ord_idx)):
                off += 1
            for k in range(len(cat_idx)):
                g_emb = np.zeros_like(emb[k])
                np.add.at(g_emb, Xb[:, cat_idx[k]], dZ[:, off:off + E])
                grads[f'dE{k}'] = g_emb
                off += E
            # order of grads must match param_list
            grad_list = [grads['dW1'], grads['db1'], grads['dW2'], grads['db2']] + [grads[f'dE{k}'] for k in range(len(cat_idx))]
            t += 1
            adam_step(param_list, grad_list, state, lr, t)
    return ord_mean, ord_std, emb, W1, b1, W2, b2, best_val_acc


def evaluate(X, y, ord_idx, cat_idx, ord_mean, ord_std, emb, W1, b1, W2, b2):
    logits, _, _ = forward(X, ord_idx, cat_idx, ord_mean, ord_std, emb, W1, b1, W2, b2)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def pack_weights(d, C, E, H, feature_types, ord_mean, ord_std, emb, W1, b1, W2, b2):
    """Serialize to bytes: magic, d, C, E, H, feature_types[d], then per-feature params, then matrices."""
    # magic 'EMBP' = 0x50424D45
    out = struct.pack("<5i", 0x50424D45, d, C, E, H)
    out += bytes(feature_types)  # d bytes
    # ordinal stats
    for m, s in zip(ord_mean, ord_std):
        out += struct.pack("<2f", m, s)
    # embeddings
    for e in emb:
        out += e.astype("<f4").tobytes()
    # matrices
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    feature_types = array('b', [1 if t == "categorical" else 0 for t in types]).tobytes()

    rng = np.random.default_rng(SEED)
    # split for tuning
    X_tr, y_tr, X_tune, y_tune = split_train_tune(X, y, 0.2)

    best_acc = -1.0
    best_cfg = None
    best_params = None

    # grid search
    for E in GRID['E']:
        for H in GRID['H']:
            for lr in GRID['lr']:
                for L2 in GRID['L2']:
                    print(f"Trying E={E} H={H} lr={lr} L2={L2}", file=sys.stderr)
                    params = train_loop(X_tr, y_tr, ord_idx, cat_idx, C, E, H, lr, L2,
                                         GRID['epochs_grid'], GRID['batch'], rng, None)
                    ord_mean, ord_std, emb, W1, b1, W2, b2, _ = params
                    acc = evaluate(X_tune, y_tune, ord_idx, cat_idx, ord_mean, ord_std, emb, W1, b1, W2, b2)
                    print(f"  tune acc={acc:.4f}", file=sys.stderr)
                    if acc > best_acc:
                        best_acc = acc
                        best_cfg = (E, H, lr, L2)
                        best_params = params

    E, H, lr, L2 = best_cfg
    print(f"Best config: E={E} H={H} lr={lr} L2={L2} acc={best_acc:.4f}", file=sys.stderr)
    # retrain on full data
    ord_mean, ord_std, emb, W1, b1, W2, b2, _ = train_loop(X, y, ord_idx, cat_idx, C, E, H, lr, L2,
                                                            GRID['epochs_full'], GRID['batch'], rng, best_params)
    # final evaluation on full train (just for info)
    acc_full = evaluate(X, y, ord_idx, cat_idx, ord_mean, ord_std, emb, W1, b1, W2, b2)
    print(f"Full train acc={acc_full:.4f}", file=sys.stderr)

    weights = pack_weights(d, C, E, H, feature_types, ord_mean, ord_std, emb, W1, b1, W2, b2)
    open(sys.argv[4], "wb").write(weights)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output record: 1 byte class index.
 * Weights format (little-endian):
 *   uint32 magic = 0x50424D45 ('EMBP')
 *   int32 d, C, E, H
 *   char feature_types[d]  (0=ordinal, 1=categorical)
 *   per ordinal: float mean, float std
 *   per categorical: float emb[256][E]
 *   float W1[D][H], b1[H], W2[H][C], b2[C]  where D = #ordinal + #categorical*E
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *xb = N ? slurp(argv[2], &nx) : NULL;

    const uint32_t *hdr = (const uint32_t *)wb;
    if (nw < 20 || hdr[0] != 0x50424D45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hdr[1], C = (int)hdr[2], E = (int)hdr[3], H = (int)hdr[4];
    if (C < 1 || C > 256 || d < 1 || d > 256 || E < 1 || E > 64 || H < 1 || H > 256) {
        fprintf(stderr, "bad header values\n"); return 3;
    }
    const unsigned char *ft = wb + 20;
    if (20 + d > nw) { fprintf(stderr, "truncated feature types\n"); return 3; }

    int n_ord = 0, n_cat = 0;
    for (int i = 0; i < d; i++) {
        if (ft[i] == 0) n_ord++;
        else if (ft[i] == 1) n_cat++;
        else { fprintf(stderr, "invalid feature type\n"); return 3; }
    }
    int D = n_ord + n_cat * E;
    long expected = 20 + d + 2L * n_ord * 4 + (long)n_cat * 256 * E * 4
                    + (long)D * H * 4 + (long)H * 4
                    + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(wb + 20 + d);
    float *ord_mean = (float *)ptr; ptr += n_ord;
    float *ord_std  = (float *)ptr; ptr += n_ord;

    const float **cat_emb = malloc(n_cat * sizeof(float *));
    for (int i = 0; i < n_cat; i++) {
        cat_emb[i] = (float *)ptr;
        ptr += 256 * E;
    }
    const float *W1 = ptr; ptr += (long)D * H;
    const float *b1 = ptr; ptr += H;
    const float *W2 = ptr; ptr += (long)H * C;
    const float *b2 = ptr;

    float *hidden = malloc(H * sizeof(float));
    float *output = malloc(C * sizeof(float));
    float *concat = malloc(D * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xb, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int off = 0;
        for (int j = 0, oi = 0, ci = 0; j < d; j++) {
            if (ft[j] == 0) { // ordinal
                concat[off++] = (xi[j] - ord_mean[oi]) / ord_std[oi];
                oi++;
            } else { // categorical
                const float *emb = cat_emb[ci] + (long)xi[j] * E;
                for (int e = 0; e < E; e++) concat[off++] = emb[e];
                ci++;
            }
        }

        // hidden = ReLU(concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < D; j++) sum += concat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            output[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (output[c] > output[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```