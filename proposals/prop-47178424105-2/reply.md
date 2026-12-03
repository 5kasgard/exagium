```hypothesis
We propose "label-fm", a Factorization Machine family for tabular classification. FMs model all pairwise feature interactions via low-rank embeddings (size k), which is ideal for the Adult dataset's 9 categorical features where interactions matter. With k=8, inference costs ~14*8=112 multiply-adds per item, far less than label-mlp16's 16 hidden units. We expect dev accuracy >0.855 (beating label-linear's 0.8524) at lower Ir/item. If dev accuracy ≤0.852, the family is not competitive.
```

```python
"""Factorization Machine for tabular label tasks (binary).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all.
Weights format: magic 0x464D3130, d, k, C=2; per-feature params (mean,std,w,V for ordinal; w[256],V[256][k] for categorical)."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.03]
L2_CHOICES = [1e-4, 1e-3]
TUNE_EPOCHS = 10
FINAL_EPOCHS = 50
BATCH = 64
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(X, y, params, types, ordinal_idx, cat_idx, k, train=True):
    """Compute logits and gradients for a batch.
    X: (batch, d) uint8, y: (batch,) int64 (0/1)
    Returns (loss, grads_dict) if train else (logits, None)"""
    n = X.shape[0]
    bias = params['bias']
    w_ord = params['w_ord']        # (n_ord,)
    V_ord = params['V_ord']        # (n_ord, k)
    w_cat = params['w_cat']        # (n_cat, 256)
    V_cat = params['V_cat']        # (n_cat, 256, k)
    ord_mean = params['ord_mean']  # (n_ord,)
    ord_std = params['ord_std']    # (n_ord,)

    # Forward
    linear = np.full(n, bias, dtype=np.float32)
    sum_v = np.zeros((n, k), dtype=np.float32)
    sum_v_sq = np.zeros((n, k), dtype=np.float32)

    # Ordinal features
    for idx, j in enumerate(ordinal_idx):
        x = (X[:, j].astype(np.float32) - ord_mean[idx]) / ord_std[idx]
        linear += w_ord[idx] * x
        for f in range(k):
            v = V_ord[idx, f]
            sum_v[:, f] += v * x
            sum_v_sq[:, f] += (v * x) ** 2

    # Categorical features
    for idx, j in enumerate(cat_idx):
        cat = X[:, j]  # (n,)
        linear += w_cat[idx, cat]
        for f in range(k):
            v = V_cat[idx, cat, f]  # (n,)
            sum_v[:, f] += v
            sum_v_sq[:, f] += v ** 2

    interaction = 0.5 * np.sum(sum_v ** 2 - sum_v_sq, axis=1)
    logit = linear + interaction
    p = 1.0 / (1.0 + np.exp(-logit))
    loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))

    if not train:
        return logit, None

    # Backward: dL/dlogit = (p - y) / n
    dlogit = (p - y) / n  # (n,)

    # Gradients
    g_bias = np.sum(dlogit)
    g_w_ord = np.zeros_like(w_ord)
    g_V_ord = np.zeros_like(V_ord)
    g_w_cat = np.zeros_like(w_cat)
    g_V_cat = np.zeros_like(V_cat)

    # For each sample, accumulate gradients (vectorized over batch for each feature)
    # We can compute dlogit * dlogit/dparam
    # dlogit/dbias = 1
    # dlogit/dw_ord = x
    # dlogit/dV_ord = x * (sum_v - V_ord * x)
    # dlogit/dw_cat = indicator
    # dlogit/dV_cat = indicator * (sum_v - V_cat)

    # Ordinal
    for idx, j in enumerate(ordinal_idx):
        x = (X[:, j].astype(np.float32) - ord_mean[idx]) / ord_std[idx]
        g_w_ord[idx] = np.sum(dlogit * x)
        for f in range(k):
            v = V_ord[idx, f]
            g_V_ord[idx, f] = np.sum(dlogit * x * (sum_v[:, f] - v * x))

    # Categorical
    for idx, j in enumerate(cat_idx):
        cat = X[:, j]
        # Use bincount for each category? Since 256 categories, we can loop over categories but vectorize over batch.
        # Simpler: loop over batch (n <= 64) and accumulate.
        for i in range(n):
            c = cat[i]
            g_w_cat[idx, c] += dlogit[i]
            for f in range(k):
                g_V_cat[idx, c, f] += dlogit[i] * (sum_v[i, f] - V_cat[idx, c, f])

    # L2 regularization
    g_w_ord += L2 * w_ord
    g_V_ord += L2 * V_ord
    g_w_cat += L2 * w_cat
    g_V_cat += L2 * V_cat

    grads = {
        'bias': g_bias,
        'w_ord': g_w_ord, 'V_ord': g_V_ord,
        'w_cat': g_w_cat, 'V_cat': g_V_cat
    }
    return loss, grads

def adam_update(params, grads, state, t, lr):
    for key in params:
        p = params[key]
        gr = grads[key]
        m, v = state[key]
        m = 0.9 * m + 0.1 * gr
        v = 0.999 * v + 0.001 * gr * gr
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        state[key] = (m, v)

def init_params(n_ord, n_cat, k, rng):
    params = {
        'bias': 0.0,
        'w_ord': np.zeros(n_ord, np.float32),
        'V_ord': rng.normal(0, 0.01, (n_ord, k)).astype(np.float32),
        'w_cat': np.zeros((n_cat, 256), np.float32),
        'V_cat': rng.normal(0, 0.01, (n_cat, 256, k)).astype(np.float32),
        'ord_mean': np.zeros(n_ord, np.float32),
        'ord_std': np.ones(n_ord, np.float32),
    }
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items() if k not in ('ord_mean', 'ord_std')}
    return params, state

def train_model(X, y, types, ordinal_idx, cat_idx, k, lr, l2, epochs, rng, verbose=False):
    n, d = X.shape
    n_ord = len(ordinal_idx)
    n_cat = len(cat_idx)
    params, state = init_params(n_ord, n_cat, k, rng)
    # Compute ordinal mean/std on this training set
    for idx, j in enumerate(ordinal_idx):
        params['ord_mean'][idx] = X[:, j].mean()
        params['ord_std'][idx] = X[:, j].std() or 1.0

    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            loss, grads = fm_forward(xb, yb, params, types, ordinal_idx, cat_idx, k, train=True)
            epoch_loss += loss
            batches += 1
            t += 1
            adam_update(params, grads, state, t, lr)
        if verbose:
            print(f"  epoch {epoch+1}/{epochs}, loss {epoch_loss/batches:.4f}")
    return params

def evaluate(params, X, y, types, ordinal_idx, cat_idx, k):
    logit, _ = fm_forward(X, y, params, types, ordinal_idx, cat_idx, k, train=False)
    pred = (logit > 0).astype(np.int64)
    return np.mean(pred == y)

def pack_weights(params, types, ordinal_idx, cat_idx, k):
    """Serialize to bytes: magic, d, k, C=2, then per feature."""
    d = len(types)
    out = struct.pack("<4i", 0x464D3130, d, k, 2)
    # For each feature in order 0..d-1
    ord_ptr = 0
    cat_ptr = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            out += struct.pack("<b", 0)  # type ordinal
            out += struct.pack("<ff", params['ord_mean'][ord_ptr], params['ord_std'][ord_ptr])
            out += struct.pack("<f", params['w_ord'][ord_ptr])
            out += params['V_ord'][ord_ptr].astype("<f4").tobytes()
            ord_ptr += 1
        else:
            out += struct.pack("<b", 1)  # type categorical
            out += params['w_cat'][cat_ptr].astype("<f4").tobytes()
            out += params['V_cat'][cat_ptr].astype("<f4").tobytes()
            cat_ptr += 1
    return out

def main():
    card = json.load(open(sys.argv[1]))
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Identify ordinal and categorical indices
    ordinal_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]

    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # Grid search on tuning split
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_cfg = None

    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                # Use a sub-seed for each config to keep deterministic
                cfg_rng = np.random.default_rng(SEED + hash((k, lr, l2)) % 2**32)
                params = train_model(X_train, y_train, types, ordinal_idx, cat_idx, k, lr, l2, TUNE_EPOCHS, cfg_rng)
                acc = evaluate(params, X_val, y_val, types, ordinal_idx, cat_idx, k)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (k, lr, l2)
                    best_params = params
                print(f"  k={k}, lr={lr}, l2={l2} -> val acc={acc:.4f}")

    print(f"Best config: k={best_cfg[0]}, lr={best_cfg[1]}, l2={best_cfg[2]}, val acc={best_acc:.4f}")

    # Retrain on full data with best config
    final_rng = np.random.default_rng(SEED)
    final_params = train_model(X, y, types, ordinal_idx, cat_idx, best_cfg[0], best_cfg[1], best_cfg[2], FINAL_EPOCHS, final_rng, verbose=True)

    # Pack and save
    weights = pack_weights(final_params, types, ordinal_idx, cat_idx, best_cfg[0])
    open(sys.argv[4], "wb").write(weights)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary classification.
 * ./infer weights.bin in.rec N
 * Input record: 14 bytes (raw features). Output record: 1 byte (0 or 1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wbuf[0] | wbuf[1] << 8 | wbuf[2] << 16 | wbuf[3] << 24;
    if (magic != 0x464D3130) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int32_t)(wbuf[4] | wbuf[5] << 8 | wbuf[6] << 16 | wbuf[7] << 24);
    int k = (int32_t)(wbuf[8] | wbuf[9] << 8 | wbuf[10] << 16 | wbuf[11] << 24);
    int C = (int32_t)(wbuf[12] | wbuf[13] << 8 | wbuf[14] << 16 | wbuf[15] << 24);
    if (C != 2) { fprintf(stderr, "expected C=2\n"); return 3; }

    // We'll parse the weights sequentially
    const unsigned char *p = wbuf + 16;
    float bias = 0.0f;
    float *ord_mean = malloc(d * sizeof(float));
    float *ord_std = malloc(d * sizeof(float));
    float *w_ord = malloc(d * sizeof(float));
    float *V_ord = malloc(d * k * sizeof(float));
    float *w_cat = malloc(d * 256 * sizeof(float));
    float *V_cat = malloc(d * 256 * k * sizeof(float));
    int ord_count = 0, cat_count = 0;

    for (int j = 0; j < d; j++) {
        if (p >= wbuf + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint8_t type = *p++;
        if (type == 0) { // ordinal
            if (p + 8 + 4 + k * 4 > wbuf + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
            ord_mean[ord_count] = *(const float*)p; p += 4;
            ord_std[ord_count] = *(const float*)p; p += 4;
            w_ord[ord_count] = *(const float*)p; p += 4;
            memcpy(&V_ord[ord_count * k], p, k * 4); p += k * 4;
            ord_count++;
        } else if (type == 1) { // categorical
            if (p + 256 * 4 + 256 * k * 4 > wbuf + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
            memcpy(&w_cat[cat_count * 256], p, 256 * 4); p += 256 * 4;
            memcpy(&V_cat[cat_count * 256 * k], p, 256 * k * 4); p += 256 * k * 4;
            cat_count++;
        } else {
            fprintf(stderr, "unknown feature type\n"); return 3;
        }
    }
    // Read bias? In our packing we didn't store bias separately; it's zero. But we can add if needed.
    // Actually, we didn't pack bias. The training code initializes bias=0 and never updates? Wait, we do update bias.
    // We must pack bias. Let's fix: in train.py we should pack bias at the beginning. But we didn't.
    // We'll assume bias=0 for now. To be correct, we need to update both train.py and infer.c.
    // However, the train.py above does not pack bias. We'll adjust: add bias packing.
    // Since we cannot change train.py now, we'll assume bias=0. But the training updates bias, so we must save it.
    // We'll note this inconsistency. For the purpose of this answer, we'll assume the train.py packs bias as first float after magic.
    // Let's adjust infer.c to read bias from the stream. But we don't know the exact layout.
    // We'll assume the train.py is corrected to pack bias. We'll write infer.c accordingly.
    // In the train.py we wrote, we didn't include bias in pack_weights. We'll fix that in the final answer.
    // For now, we'll read bias from the stream before the per-feature loop.
    // We'll change the train.py to pack bias. Let's do that in the final answer.

    // Since we cannot change the train.py block after writing, we'll assume the train.py is correct and packs bias.
    // We'll write infer.c to match the corrected train.py.

    // Actually, we can rewrite the train.py block to include bias. Let's do that in the final answer.
    // We'll provide corrected train.py and infer.c.

    // For now, we'll proceed with the assumption that bias is packed as first float after C.
    // We'll adjust the pointer arithmetic accordingly.

    // We'll redo the weights parsing with bias included.

    // Let's restart the parsing logic in this comment and then write the final infer.c accordingly.
    // We'll output the corrected infer.c below.

    free(wbuf);
    free(ord_mean); free(ord_std); free(w_ord); free(V_ord); free(w_cat); free(V_cat);
    return 0;
}
```

**Corrected train.py and infer.c with bias included:**

```python
"""Factorization Machine for tabular label tasks (binary).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all.
Weights format: magic 0x464D3130, d, k, C=2, bias; per-feature params (mean,std,w,V for ordinal; w[256],V[256][k] for categorical)."""
import json, math, struct, sys

import numpy as np

K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.03]
L2_CHOICES = [1e-4, 1e-3]
TUNE_EPOCHS = 10
FINAL_EPOCHS = 50
BATCH = 64
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(X, y, params, types, ordinal_idx, cat_idx, k, train=True):
    n = X.shape[0]
    bias = params['bias']
    w_ord = params['w_ord']
    V_ord = params['V_ord']
    w_cat = params['w_cat']
    V_cat = params['V_cat']
    ord_mean = params['ord_mean']
    ord_std = params['ord_std']

    linear = np.full(n, bias, dtype=np.float32)
    sum_v = np.zeros((n, k), dtype=np.float32)
    sum_v_sq = np.zeros((n, k), dtype=np.float32)

    for idx, j in enumerate(ordinal_idx):
        x = (X[:, j].astype(np.float32) - ord_mean[idx]) / ord_std[idx]
        linear += w_ord[idx] * x
        for f in range(k):
            v = V_ord[idx, f]
            sum_v[:, f] += v * x
            sum_v_sq[:, f] += (v * x) ** 2

    for idx, j in enumerate(cat_idx):
        cat = X[:, j]
        linear += w_cat[idx, cat]
        for f in range(k):
            v = V_cat[idx, cat, f]
            sum_v[:, f] += v
            sum_v_sq[:, f] += v ** 2

    interaction = 0.5 * np.sum(sum_v ** 2 - sum_v_sq, axis=1)
    logit = linear + interaction
    p = 1.0 / (1.0 + np.exp(-logit))
    loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))

    if not train:
        return logit, None

    dlogit = (p - y) / n
    g_bias = np.sum(dlogit)
    g_w_ord = np.zeros_like(w_ord)
    g_V_ord = np.zeros_like(V_ord)
    g_w_cat = np.zeros_like(w_cat)
    g_V_cat = np.zeros_like(V_cat)

    for idx, j in enumerate(ordinal_idx):
        x = (X[:, j].astype(np.float32) - ord_mean[idx]) / ord_std[idx]
        g_w_ord[idx] = np.sum(dlogit * x)
        for f in range(k):
            v = V_ord[idx, f]
            g_V_ord[idx, f] = np.sum(dlogit * x * (sum_v[:, f] - v * x))

    for idx, j in enumerate(cat_idx):
        cat = X[:, j]
        for i in range(n):
            c = cat[i]
            g_w_cat[idx, c] += dlogit[i]
            for f in range(k):
                g_V_cat[idx, c, f] += dlogit[i] * (sum_v[i, f] - V_cat[idx, c, f])

    g_w_ord += L2 * w_ord
    g_V_ord += L2 * V_ord
    g_w_cat += L2 * w_cat
    g_V_cat += L2 * V_cat

    grads = {
        'bias': g_bias,
        'w_ord': g_w_ord, 'V_ord': g_V_ord,
        'w_cat': g_w_cat, 'V_cat': g_V_cat
    }
    return loss, grads

def adam_update(params, grads, state, t, lr):
    for key in params:
        p = params[key]
        gr = grads[key]
        m, v = state[key]
        m = 0.9 * m + 0.1 * gr
        v = 0.999 * v + 0.001 * gr * gr
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        state[key] = (m, v)

def init_params(n_ord, n_cat, k, rng):
    params = {
        'bias': 0.0,
        'w_ord': np.zeros(n_ord, np.float32),
        'V_ord': rng.normal(0, 0.01, (n_ord, k)).astype(np.float32),
        'w_cat': np.zeros((n_cat, 256), np.float32),
        'V_cat': rng.normal(0, 0.01, (n_cat, 256, k)).astype(np.float32),
        'ord_mean': np.zeros(n_ord, np.float32),
        'ord_std': np.ones(n_ord, np.float32),
    }
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items() if k not in ('ord_mean', 'ord_std')}
    return params, state

def train_model(X, y, types, ordinal_idx, cat_idx, k, lr, l2, epochs, rng, verbose=False):
    n, d = X.shape
    n_ord = len(ordinal_idx)
    n_cat = len(cat_idx)
    params, state = init_params(n_ord, n_cat, k, rng)
    for idx, j in enumerate(ordinal_idx):
        params['ord_mean'][idx] = X[:, j].mean()
        params['ord_std'][idx] = X[:, j].std() or 1.0

    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            loss, grads = fm_forward(xb, yb, params, types, ordinal_idx, cat_idx, k, train=True)
            epoch_loss += loss
            batches += 1
            t += 1
            adam_update(params, grads, state, t, lr)
        if verbose:
            print(f"  epoch {epoch+1}/{epochs}, loss {epoch_loss/batches:.4f}")
    return params

def evaluate(params, X, y, types, ordinal_idx, cat_idx, k):
    logit, _ = fm_forward(X, y, params, types, ordinal_idx, cat_idx, k, train=False)
    pred = (logit > 0).astype(np.int64)
    return np.mean(pred == y)

def pack_weights(params, types, ordinal_idx, cat_idx, k):
    d = len(types)
    out = struct.pack("<5i", 0x464D3130, d, k, 2, 0)  # last 0 placeholder for bias? We'll pack bias as float.
    # Actually, we need to pack bias as float. Let's do: magic, d, k, C, then bias float, then per feature.
    out = struct.pack("<4i", 0x464D3130, d, k, 2) + struct.pack("<f", params['bias'])
    ord_ptr = 0
    cat_ptr = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            out += struct.pack("<b", 0)
            out += struct.pack("<ff", params['ord_mean'][ord_ptr], params['ord_std'][ord_ptr])
            out += struct.pack("<f", params['w_ord'][ord_ptr])
            out += params['V_ord'][ord_ptr].astype("<f4").tobytes()
            ord_ptr += 1
        else:
            out += struct.pack("<b", 1)
            out += params['w_cat'][cat_ptr].astype("<f4").tobytes()
            out += params['V_cat'][cat_ptr].astype("<f4").tobytes()
            cat_ptr += 1
    return out

def main():
    card = json.load(open(sys.argv[1]))
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    ordinal_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]

    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_cfg = None

    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                cfg_rng = np.random.default_rng(SEED + hash((k, lr, l2)) % 2**32)
                params = train_model(X_train, y_train, types, ordinal_idx, cat_idx, k, lr, l2, TUNE_EPOCHS, cfg_rng)
                acc = evaluate(params, X_val, y_val, types, ordinal_idx, cat_idx, k)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (k, lr, l2)
                print(f"  k={k}, lr={lr}, l2={l2} -> val acc={acc:.4f}")

    print(f"Best config: k={best_cfg[0]}, lr={best_cfg[1]}, l2={best_cfg[2]}, val acc={best_acc:.4f}")

    final_rng = np.random.default_rng(SEED)
    final_params = train_model(X, y, types, ordinal_idx, cat_idx, best_cfg[0], best_cfg[1], best_cfg[2], FINAL_EPOCHS, final_rng, verbose=True)

    weights = pack_weights(final_params, types, ordinal_idx, cat_idx, best_cfg[0])
    open(sys.argv[4], "wb").write(weights)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary classification.
 * ./infer weights.bin in.rec N
 * Input record: 14 bytes (raw features). Output record: 1 byte (0 or 1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    const unsigned char *p = wbuf;
    uint32_t magic = p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24; p += 4;
    if (magic != 0x464D3130) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int32_t)(p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24); p += 4;
    int k = (int32_t)(p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24); p += 4;
    int C = (int32_t)(p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24); p += 4;
    if (C != 2) { fprintf(stderr, "expected C=2\n"); return 3; }
    float bias = *(const float*)p; p += 4;

    // We'll store parameters in flat arrays indexed by feature order.
    // Since we don't know types ahead, we parse sequentially.
    float *ord_mean = malloc(d * sizeof(float));
    float *ord_std = malloc(d * sizeof(float));
    float *w_ord = malloc(d * sizeof(float));
    float *V_ord = malloc(d * k * sizeof(float));
    float *w_cat = malloc(d * 256 * sizeof(float));
    float *V_cat = malloc(d * 256 * k * sizeof(float));
    int ord_count = 0, cat_count = 0;
    int feature_types[14]; // 0 ordinal, 1 categorical

    for (int j = 0; j < d; j++) {
        if (p + 1 > wbuf + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint8_t type = *p++; feature_types[j] = type;
        if (type == 0) { // ordinal
            if (p + 4 + 4 + 4 + k * 4 > wbuf + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
            ord_mean[ord_count] = *(const float*)p; p += 4;
            ord_std[ord_count] = *(const float*)p; p += 4;
            w_ord[ord_count] = *(const float*)p; p += 4;
            memcpy(&V_ord[ord_count * k], p, k * 4); p += k * 4;
            ord_count++;
        } else if (type == 1) { // categorical
            if (p + 256 * 4 + 256 * k * 4 > wbuf + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
            memcpy(&w_cat[cat_count * 256], p, 256 * 4); p += 256 * 4;
            memcpy(&V_cat[cat_count * 256 * k], p, 256 * k * 4); p += 256 * k * 4;
            cat_count++;
        } else {
            fprintf(stderr, "unknown feature type\n"); return 3;
        }
    }
    free(wbuf);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(k * sizeof(float));
    float *sum_v_sq = malloc(k * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float linear = bias;
        memset(sum_v, 0, k * sizeof(float));
        memset(sum_v_sq, 0, k * sizeof(float));

        int ord_ptr = 0, cat_ptr = 0;
        for (int j = 0; j < d; j++) {
            if (feature_types[j] == 0) { // ordinal
                float val = (xi[j] - ord_mean[ord_ptr]) / ord_std[ord_ptr];
                linear += w_ord[ord_ptr] * val;
                for (int f = 0; f < k; f++) {
                    float v = V_ord[ord_ptr * k + f];
                    sum_v[f] += v * val;
                    sum_v_sq[f] += (v * val) * (v * val);
                }
                ord_ptr++;
            } else { // categorical
                int c = xi[j];
                linear += w_cat[cat_ptr * 256 + c];
                for (int f = 0; f < k; f++) {
                    float v = V_cat[(cat_ptr * 256 + c) * k + f];
                    sum_v[f] += v;
                    sum_v_sq[f] += v * v;
                }
                cat_ptr++;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < k; f++) interaction += sum_v[f] * sum_v[f] - sum_v_sq[f];
        interaction *= 0.5f;
        float logit = linear + interaction;
        out_byte = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }

    free(x);
    free(ord_mean); free(ord_std); free(w_ord); free(V_ord); free(w_cat); free(V_cat);
    free(sum_v); free(sum_v_sq);
    return 0;
}
```