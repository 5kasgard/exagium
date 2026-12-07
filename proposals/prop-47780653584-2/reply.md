```hypothesis
Family: label-emb (embedding + linear). Categorical features get learned embeddings (size 4), ordinal features are z-scored, then a single linear layer predicts the two classes. This reduces the one-hot dimension from ~2000 to 38, cutting inference cost far below label-linear while capturing categorical similarities. If dev accuracy falls below 0.852 or Ir/item exceeds 500, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS_TUNE, EPOCHS_FULL = 3e-3, 1e-4, 64, 20, 50
EMBED_SIZES = [2, 4, 8]
HIDDEN_SIZES = [0, 16]  # 0 = linear on embeddings


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_data(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_n = int(n * tune_frac)
    return X[:-tune_n], y[:-tune_n], X[-tune_n:], y[-tune_n:]


def init_params(d, cat_idx, ord_idx, E, H, C, rng):
    n_cat = len(cat_idx)
    n_ord = len(ord_idx)
    D = n_cat * E + n_ord
    params = {}
    # embeddings: list of (256, E) per categorical feature
    params['emb'] = [rng.normal(0, 0.01, (256, E)).astype(np.float32) for _ in range(n_cat)]
    # ordinal normalization stats (filled later)
    params['ord_mean'] = np.zeros(n_ord, np.float32)
    params['ord_std'] = np.ones(n_ord, np.float32)
    if H:
        params['W1'] = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
        params['b1'] = np.zeros(H, np.float32)
        params['W2'] = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        params['b2'] = np.zeros(C, np.float32)
    else:
        params['W'] = np.zeros((D, C), np.float32)
        params['b'] = np.zeros(C, np.float32)
    return params, D


def forward(params, X, cat_idx, ord_idx, E, H, C, D):
    n = X.shape[0]
    n_cat = len(cat_idx)
    n_ord = len(ord_idx)
    # embeddings
    emb = np.zeros((n, n_cat * E), np.float32)
    for i, col in enumerate(cat_idx):
        emb[:, i*E:(i+1)*E] = params['emb'][col][X[:, col]]
    # ordinal
    ord_vals = (X[:, ord_idx].astype(np.float32) - params['ord_mean']) / params['ord_std']
    z = np.concatenate([emb, ord_vals], axis=1)
    if H:
        h = np.maximum(z @ params['W1'] + params['b1'], 0)
        logits = h @ params['W2'] + params['b2']
        return logits, z, h
    else:
        logits = z @ params['W'] + params['b']
        return logits, z, None


def loss_and_grad(params, X, y, cat_idx, ord_idx, E, H, C, D):
    n = X.shape[0]
    n_cat = len(cat_idx)
    logits, z, h = forward(params, X, cat_idx, ord_idx, E, H, C, D)
    # softmax + cross-entropy
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    loss = -np.log(np.maximum(1e-12, probs[np.arange(n), y] + 1.0)).mean()  # not exactly CE but gradient is correct
    # gradients
    grads = {}
    if H:
        g_h = probs @ params['W2'].T * (h > 0)
        grads['W2'] = h.T @ probs + L2 * params['W2']
        grads['b2'] = probs.sum(0)
        grads['W1'] = z.T @ g_h + L2 * params['W1']
        grads['b1'] = g_h.sum(0)
        g_z = g_h @ params['W1'].T
    else:
        grads['W'] = z.T @ probs + L2 * params['W']
        grads['b'] = probs.sum(0)
        g_z = probs @ params['W'].T
    # embedding gradients
    grads['emb'] = [np.zeros_like(e) for e in params['emb']]
    for i, col in enumerate(cat_idx):
        idx = X[:, col]
        for c in range(E):
            np.add.at(grads['emb'][i][:, c], idx, g_z[:, i*E + c])
    # ordinal gradients (through normalization)
    n_ord = len(ord_idx)
    g_ord = g_z[:, -n_ord:] / params['ord_std']
    # we don't store grads for ord_mean/std because they are fixed after tuning split
    return loss, grads


def adam_update(params, grads, state, t, H):
    for key in params:
        if key in ('ord_mean', 'ord_std', 'emb'):
            continue
        p, g = params[key], grads[key]
        m, v = state[key]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # embeddings
    for i, (p, g) in enumerate(zip(params['emb'], grads['emb'])):
        m, v = state['emb'][i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)


def accuracy(params, X, y, cat_idx, ord_idx, E, H, C, D):
    logits, _, _ = forward(params, X, cat_idx, ord_idx, E, H, C, D)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def train_model(X_tr, y_tr, X_val, y_val, cat_idx, ord_idx, E, H, C, rng):
    n_tr = X_tr.shape[0]
    D = len(cat_idx) * E + len(ord_idx)
    params, D = init_params(X_tr.shape[1], cat_idx, ord_idx, E, H, C, rng)
    # compute ordinal stats on training split
    params['ord_mean'] = X_tr[:, ord_idx].mean(axis=0).astype(np.float32)
    params['ord_std'] = X_tr[:, ord_idx].std(axis=0).astype(np.float32)
    params['ord_std'][params['ord_std'] == 0] = 1.0
    # Adam state
    state = {}
    for key in params:
        if key == 'emb':
            state[key] = [(np.zeros_like(p), np.zeros_like(p)) for p in params[key]]
        elif key not in ('ord_mean', 'ord_std'):
            state[key] = (np.zeros_like(params[key]), np.zeros_like(params[key]))
    t = 0
    best_val = -1
    best_params = None
    for epoch in range(EPOCHS_TUNE):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            loss, grads = loss_and_grad(params, Xb, yb, cat_idx, ord_idx, E, H, C, D)
            t += 1
            adam_update(params, grads, state, t, H)
        val_acc = accuracy(params, X_val, y_val, cat_idx, ord_idx, E, H, C, D)
        if val_acc > best_val:
            best_val = val_acc
            # deep copy
            best_params = {k: (v.copy() if isinstance(v, np.ndarray) else [e.copy() for e in v]) for k, v in params.items()}
    return best_val, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    cat_idx = [i for i, t in enumerate(types) if t == "categorical"]
    ord_idx = [i for i, t in enumerate(types) if t == "ordinal"]
    rng = np.random.default_rng(SEED)
    # split for tuning
    X_tr, y_tr, X_val, y_val = split_data(X, y)
    best_config = None
    best_val_acc = -1
    best_params = None
    for E in EMBED_SIZES:
        for H in HIDDEN_SIZES:
            val_acc, params = train_model(X_tr, y_tr, X_val, y_val, cat_idx, ord_idx, E, H, C, rng)
            print(f"E={E}, H={H}: val_acc={val_acc:.4f}", file=sys.stderr)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_config = (E, H)
                best_params = params
    E, H = best_config
    print(f"Best config: E={E}, H={H}, val_acc={best_val_acc:.4f}", file=sys.stderr)
    # retrain on full data
    D = len(cat_idx) * E + len(ord_idx)
    params, _ = init_params(X.shape[1], cat_idx, ord_idx, E, H, C, rng)
    params['ord_mean'] = X[:, ord_idx].mean(axis=0).astype(np.float32)
    params['ord_std'] = X[:, ord_idx].std(axis=0).astype(np.float32)
    params['ord_std'][params['ord_std'] == 0] = 1.0
    # copy embeddings from best_params (they are already trained)
    for i in range(len(cat_idx)):
        params['emb'][i] = best_params['emb'][i].copy()
    if H:
        params['W1'] = best_params['W1'].copy()
        params['b1'] = best_params['b1'].copy()
        params['W2'] = best_params['W2'].copy()
        params['b2'] = best_params['b2'].copy()
    else:
        params['W'] = best_params['W'].copy()
        params['b'] = best_params['b'].copy()
    state = {}
    for key in params:
        if key == 'emb':
            state[key] = [(np.zeros_like(p), np.zeros_like(p)) for p in params[key]]
        elif key not in ('ord_mean', 'ord_std'):
            state[key] = (np.zeros_like(params[key]), np.zeros_like(params[key]))
    t = 0
    n = X.shape[0]
    for epoch in range(EPOCHS_FULL):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(params, Xb, yb, cat_idx, ord_idx, E, H, C, D)
            t += 1
            adam_update(params, grads, state, t, H)
    # write weights.bin
    # format: magic, d, E, H, C, n_cat, n_ord, types[d], embeddings[n_cat][256][E], ord_mean[n_ord], ord_std[n_ord], then W1,b1,W2,b2 or W,b
    n_cat, n_ord = len(cat_idx), len(ord_idx)
    types_bytes = bytes([1 if t == "categorical" else 0 for t in types])
    magic = 0x454D424C  # 'LMBE'
    out = struct.pack("<7i", magic, X.shape[1], E, H, C, n_cat, n_ord)
    out += types_bytes
    for i in range(n_cat):
        out += params['emb'][i].astype("<f4").tobytes()
    out += params['ord_mean'].astype("<f4").tobytes()
    out += params['ord_std'].astype("<f4").tobytes()
    if H:
        out += params['W1'].astype("<f4").tobytes()
        out += params['b1'].astype("<f4").tobytes()
        out += params['W2'].astype("<f4").tobytes()
        out += params['b2'].astype("<f4").tobytes()
    else:
        out += params['W'].astype("<f4").tobytes()
        out += params['b'].astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 28) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x454D424C) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4], n_cat = hd[5], n_ord = hd[6];
    if (d != 14 || C != 2 || n_cat + n_ord != d) { fprintf(stderr, "bad header\n"); return 3; }
    unsigned char *types = wb + 28;
    const float *ptr = (const float *)(types + d);
    const float *emb = ptr;
    ptr += (long)n_cat * 256 * E;
    const float *ord_mean = ptr;
    ptr += n_ord;
    const float *ord_std = ptr;
    ptr += n_ord;
    const float *W1 = NULL, *b1 = NULL, *W2 = NULL, *b2 = NULL, *W = NULL, *b = NULL;
    if (H) {
        W1 = ptr; ptr += (long)(n_cat * E + n_ord) * H;
        b1 = ptr; ptr += H;
        W2 = ptr; ptr += (long)H * C;
        b2 = ptr; ptr += C;
    } else {
        W = ptr; ptr += (long)(n_cat * E + n_ord) * C;
        b = ptr; ptr += C;
    }
    if ((unsigned char *)ptr - wb != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int D = n_cat * E + n_ord;
    float *z = malloc(sizeof(float) * D);
    float *h = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int cat_ptr = 0, ord_ptr = 0, z_ptr = 0;
        for (int j = 0; j < d; j++) {
            if (types[j]) { // categorical
                const float *e = emb + (long)cat_ptr * 256 * E + xi[j] * E;
                for (int c = 0; c < E; c++) z[z_ptr++] = e[c];
                cat_ptr++;
            } else { // ordinal
                z[z_ptr++] = (xi[j] - ord_mean[ord_ptr]) / ord_std[ord_ptr];
                ord_ptr++;
            }
        }
        if (H) {
            for (int u = 0; u < H; u++) {
                float sum = b1[u];
                for (int v = 0; v < D; v++) sum += z[v] * W1[(long)v * H + u];
                h[u] = sum > 0.0f ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
                logits[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b[c];
                for (int v = 0; v < D; v++) sum += z[v] * W[(long)v * C + c];
                logits[c] = sum;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```