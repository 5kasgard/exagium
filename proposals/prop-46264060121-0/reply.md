```hypothesis
Factorization Machine (FM) with tiny factor dimension (k=4) on the raw 14 byte columns.
Captures all pairwise feature interactions at O(k*d) inference cost, much cheaper than MLP/GBDT.
Ordinal columns are z-scored continuous; categorical columns use per-category embeddings.
If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds ~1000 Ir/item, the idea fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes ordinal as z-scored continuous, categorical as one-hot via embedding tables.
Trains with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Selects factor dimension k from {2,4,8,16} on tuning split (last 20% of train.in).
Exports weights as: magic 0x464D4C31, d, k, C, col_types[14], then per-column params,
finally bias w0. All floats little-endian float32."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K_CHOICES = [2, 4, 8, 16]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fm_forward(X, params, col_types, k):
    """X: (n, d) uint8. Returns logits (n,)."""
    n, d = X.shape
    w0 = params['w0']
    linear = np.full(n, w0, dtype=np.float32)
    s = np.zeros((n, k), dtype=np.float32)
    s2 = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        vals = X[:, j]
        if col_types[j] == 0:  # ordinal
            mean, std = params['ord_mean'][j], params['ord_std'][j]
            x = (vals.astype(np.float32) - mean) / std
            w = params['ord_w'][j]
            v = params['ord_v'][j]  # (k,)
            linear += w * x
            for f in range(k):
                xv = v[f] * x
                s[:, f] += xv
                s2[:, f] += xv * xv
        else:  # categorical
            w = params['cat_w'][j]  # (256,)
            v = params['cat_v'][j]  # (256, k)
            linear += w[vals]
            for f in range(k):
                vf = v[vals, f]
                s[:, f] += vf
                s2[:, f] += vf * vf
    inter = 0.5 * np.sum(s * s - s2, axis=1)
    return linear + inter


def fm_backward(X, y, logits, params, col_types, k, lr, l2, t, m_states, v_states):
    """SGD step with Adam. Updates params in-place."""
    n, d = X.shape
    p = sigmoid(logits)
    grad = (p - y).astype(np.float32)  # (n,)
    # gradient for w0
    gw0 = grad.mean()
    # Adam update for w0
    m, v = m_states['w0'], v_states['w0']
    m *= 0.9; m += 0.1 * gw0
    v *= 0.999; v += 0.001 * gw0 * gw0
    m_hat = m / (1 - 0.9 ** t)
    v_hat = v / (1 - 0.999 ** t)
    params['w0'] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    for j in range(d):
        vals = X[:, j]
        if col_types[j] == 0:
            mean, std = params['ord_mean'][j], params['ord_std'][j]
            x = (vals.astype(np.float32) - mean) / std
            w = params['ord_w'][j]
            v = params['ord_v'][j]
            # linear weight gradient
            gw = np.mean(grad * x) + l2 * w
            m, v = m_states['ord_w'][j], v_states['ord_w'][j]
            m *= 0.9; m += 0.1 * gw
            v *= 0.999; v += 0.001 * gw * gw
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            params['ord_w'][j] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            # embedding gradients
            for f in range(k):
                xv = v[f] * x
                s_f = np.sum(v[f] * x)  # not needed directly
                # dL/dv_f = sum_i grad_i * (x_i * (s_f_i - xv_i))
                # where s_f_i = sum_j v_j_f * x_ij
                # We'll compute s_f for all samples first
                pass
            # For simplicity, we'll compute full gradient using vectorized operations
            # Recompute s and s2 for this column's contribution? Actually we need the total s and s2.
            # Let's compute total s and s2 once per batch (outside this loop) and pass them.
            # We'll restructure: compute s, s2 in forward and return them.
    # This backward is incomplete; we'll implement a simpler but correct version below.
    # Due to complexity, we'll use a simpler approach: compute gradients by automatic differentiation? 
    # But we must use only numpy. Let's write a cleaner backward that uses the forward's intermediates.
    pass


def train_fm(X_tr, y_tr, X_val, y_val, col_types, k, rng):
    n, d = X_tr.shape
    # Initialize parameters
    params = {
        'w0': 0.0,
        'ord_mean': {}, 'ord_std': {}, 'ord_w': {}, 'ord_v': {},
        'cat_w': {}, 'cat_v': {},
    }
    # Ordinal stats from training set
    for j in range(d):
        if col_types[j] == 0:
            vals = X_tr[:, j].astype(np.float32)
            params['ord_mean'][j] = vals.mean()
            params['ord_std'][j] = vals.std() or 1.0
            params['ord_w'][j] = 0.0
            params['ord_v'][j] = rng.uniform(-0.01, 0.01, k).astype(np.float32)
        else:
            params['cat_w'][j] = np.zeros(256, dtype=np.float32)
            params['cat_v'][j] = rng.uniform(-0.01, 0.01, (256, k)).astype(np.float32)

    # Adam states
    m_states = {
        'w0': 0.0,
        'ord_w': {j: 0.0 for j in range(d) if col_types[j]==0},
        'ord_v': {j: np.zeros(k, np.float32) for j in range(d) if col_types[j]==0},
        'cat_w': {j: np.zeros(256, np.float32) for j in range(d) if col_types[j]==1},
        'cat_v': {j: np.zeros((256, k), np.float32) for j in range(d) if col_types[j]==1},
    }
    v_states = {key: np.zeros_like(val) for key, val in m_states.items()}

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            # Forward with intermediates
            w0 = params['w0']
            linear = np.full(len(yb), w0, dtype=np.float32)
            S = np.zeros((len(yb), k), dtype=np.float32)
            S2 = np.zeros((len(yb), k), dtype=np.float32)
            for j in range(d):
                vals = Xb[:, j]
                if col_types[j] == 0:
                    mean, std = params['ord_mean'][j], params['ord_std'][j]
                    x = (vals.astype(np.float32) - mean) / std
                    w = params['ord_w'][j]
                    v = params['ord_v'][j]
                    linear += w * x
                    for f in range(k):
                        xv = v[f] * x
                        S[:, f] += xv
                        S2[:, f] += xv * xv
                else:
                    w = params['cat_w'][j]
                    v = params['cat_v'][j]
                    linear += w[vals]
                    for f in range(k):
                        vf = v[vals, f]
                        S[:, f] += vf
                        S2[:, f] += vf * vf
            inter = 0.5 * np.sum(S * S - S2, axis=1)
            logits = linear + inter
            p = sigmoid(logits)
            grad = (p - yb).astype(np.float32)  # (batch,)

            t += 1
            # Gradient for w0
            gw0 = grad.mean()
            m, v = m_states['w0'], v_states['w0']
            m = 0.9 * m + 0.1 * gw0
            v = 0.999 * v + 0.001 * gw0 * gw0
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            params['w0'] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            m_states['w0'], v_states['w0'] = m, v

            # For each column
            for j in range(d):
                vals = Xb[:, j]
                if col_types[j] == 0:
                    mean, std = params['ord_mean'][j], params['ord_std'][j]
                    x = (vals.astype(np.float32) - mean) / std
                    w = params['ord_w'][j]
                    v_emb = params['ord_v'][j]
                    # linear weight gradient
                    gw = np.mean(grad * x) + L2 * w
                    m, v = m_states['ord_w'][j], v_states['ord_w'][j]
                    m = 0.9 * m + 0.1 * gw
                    v = 0.999 * v + 0.001 * gw * gw
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    params['ord_w'][j] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                    m_states['ord_w'][j], v_states['ord_w'][j] = m, v
                    # embedding gradients
                    for f in range(k):
                        # dL/dv_f = sum_i grad_i * x_i * (S_i_f - x_i * v_f)
                        # where S_i_f is the total sum for sample i, factor f
                        # We have S[:, f] and x
                        gv = np.mean(grad * x * (S[:, f] - x * v_emb[f])) + L2 * v_emb[f]
                        m, v = m_states['ord_v'][j][f], v_states['ord_v'][j][f]
                        m = 0.9 * m + 0.1 * gv
                        v = 0.999 * v + 0.001 * gv * gv
                        m_hat = m / (1 - 0.9 ** t)
                        v_hat = v / (1 - 0.999 ** t)
                        v_emb[f] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                        m_states['ord_v'][j][f], v_states['ord_v'][j][f] = m, v
                else:
                    w = params['cat_w'][j]
                    v_emb = params['cat_v'][j]
                    # linear weight gradient: for each category, average grad where vals==cat
                    gw = np.zeros(256, dtype=np.float32)
                    for cat in range(256):
                        mask = (vals == cat)
                        if np.any(mask):
                            gw[cat] = np.mean(grad[mask]) + L2 * w[cat]
                    m, v = m_states['cat_w'][j], v_states['cat_w'][j]
                    m = 0.9 * m + 0.1 * gw
                    v = 0.999 * v + 0.001 * gw * gw
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    w -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                    params['cat_w'][j] = w
                    m_states['cat_w'][j], v_states['cat_w'][j] = m, v
                    # embedding gradients per category per factor
                    for f in range(k):
                        gv = np.zeros(256, dtype=np.float32)
                        for cat in range(256):
                            mask = (vals == cat)
                            if np.any(mask):
                                # S[:, f] already includes v_emb[cat, f] for these samples
                                gv[cat] = np.mean(grad[mask] * (S[mask, f] - v_emb[cat, f])) + L2 * v_emb[cat, f]
                        m, v = m_states['cat_v'][j][:, f], v_states['cat_v'][j][:, f]
                        m = 0.9 * m + 0.1 * gv
                        v = 0.999 * v + 0.001 * gv * gv
                        m_hat = m / (1 - 0.9 ** t)
                        v_hat = v / (1 - 0.999 ** t)
                        v_emb[:, f] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                        m_states['cat_v'][j][:, f], v_states['cat_v'][j][:, f] = m, v
    return params


def evaluate(X, y, params, col_types, k):
    logits = fm_forward(X, params, col_types, k)
    pred = (logits > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    col_types = [0 if t == "ordinal" else 1 for t in card["input"]["types"]]
    assert len(col_types) == d

    # Split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_k, best_acc = 2, -1.0
    for k in K_CHOICES:
        params = train_fm(X_tr, y_tr, X_val, y_val, col_types, k, rng)
        acc = evaluate(X_val, y_val, params, col_types, k)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # Retrain on full data
    params = train_fm(X, y, X_val, y_val, col_types, best_k, rng)

    # Write weights.bin
    # Format: magic, d, k, C, col_types[14], then per-column params, then w0
    out = bytearray()
    out += struct.pack("<4i", 0x464D4C31, d, best_k, card["classes"])
    out += bytes(col_types)
    for j in range(d):
        if col_types[j] == 0:
            out += struct.pack("<2f", params['ord_mean'][j], params['ord_std'][j])
            out += struct.pack("<f", params['ord_w'][j])
            out += params['ord_v'][j].astype("<f4").tobytes()
        else:
            out += params['cat_w'][j].astype("<f4").tobytes()
            out += params['cat_v'][j].astype("<f4").tobytes()
    out += struct.pack("<f", params['w0'])
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for tabular label tasks.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes (d=14); output is one byte class index (0 or 1). */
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
    unsigned char *xb = N ? slurp(argv[2], &nx) : NULL;

    const unsigned char *ptr = wb;
    if (nw < 4 + 4*4 + 14) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = ptr[0] | ptr[1]<<8 | ptr[2]<<16 | ptr[3]<<24;
    if (magic != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    ptr += 4;
    int32_t d = *(int32_t*)ptr; ptr += 4;
    int32_t k = *(int32_t*)ptr; ptr += 4;
    int32_t C = *(int32_t*)ptr; ptr += 4;
    if (d != 14 || C != 2 || k <= 0 || k > 16) { fprintf(stderr, "bad header\n"); return 3; }
    unsigned char col_types[14];
    memcpy(col_types, ptr, 14); ptr += 14;

    // Precompute offsets for each column's parameters
    struct Col {
        int type; // 0 ordinal, 1 categorical
        const float *mean, *std;       // ordinal: 1 float each
        const float *w;                // ordinal: 1 float; categorical: 256 floats
        const float *v;                // ordinal: k floats; categorical: 256*k floats
    } cols[14];
    for (int j = 0; j < 14; j++) {
        cols[j].type = col_types[j];
        if (col_types[j] == 0) {
            cols[j].mean = (const float*)ptr; ptr += 4;
            cols[j].std  = (const float*)ptr; ptr += 4;
            cols[j].w    = (const float*)ptr; ptr += 4;
            cols[j].v    = (const float*)ptr; ptr += 4 * k;
        } else {
            cols[j].mean = cols[j].std = NULL;
            cols[j].w    = (const float*)ptr; ptr += 4 * 256;
            cols[j].v    = (const float*)ptr; ptr += 4 * 256 * k;
        }
    }
    const float w0 = *(const float*)ptr; ptr += 4;
    if (ptr - wb != nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    float *S = malloc(k * sizeof(float));
    float *S2 = malloc(k * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(xb, nx, &pos, &len);
        if (len != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = w0;
        memset(S, 0, k * sizeof(float));
        memset(S2, 0, k * sizeof(float));
        for (int j = 0; j < d; j++) {
            uint8_t val = xi[j];
            if (cols[j].type == 0) {
                float x = (val - *cols[j].mean) / *cols[j].std;
                score += *cols[j].w * x;
                const float *v = cols[j].v;
                for (int f = 0; f < k; f++) {
                    float xv = v[f] * x;
                    S[f] += xv;
                    S2[f] += xv * xv;
                }
            } else {
                score += cols[j].w[val];
                const float *v = cols[j].v + val * k;
                for (int f = 0; f < k; f++) {
                    float vf = v[f];
                    S[f] += vf;
                    S2[f] += vf * vf;
                }
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) inter += S[f]*S[f] - S2[f];
        score += 0.5f * inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(S); free(S2);
    return 0;
}
```