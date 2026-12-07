```hypothesis
Family: label-fm (Factorization Machine). Adult has mixed ordinal/categorical features where pairwise interactions (e.g., education × occupation) are predictive. A degree-2 FM captures these with O(k·d) parameters (k=8) and adds only ~2× the inference cost of label-linear. If dev accuracy ≤ 0.8524 or Ir/item > 1500, the model does not justify its complexity.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyper-parameters chosen on last 20% of train.in (file order), then retrained on all train.
Weights format: magic 0x464D4C31, d, k, C, then per-class [w0, linear_table[256], emb_table[256][k], e_sq_table[256]] for each of d features.
"""
import json, math, struct, sys
import numpy as np

SEED = 1
GRID = {
    "k": [4, 8],
    "lr": [1e-3, 3e-3],
    "l2": [1e-4, 1e-3],
    "batch": [128],
    "epochs": [30],
}
VAL_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def expand(card, X):
    """Return Z (n x d_expanded), and per-feature metadata for lookup tables."""
    n, d = X.shape
    enc = []
    meta = []  # list of dicts: {'type': 'ordinal'/'categorical', 'mu':, 'sd':, 'vals':, 'map':}
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
            meta.append({"type": "ordinal", "mu": mu, "sd": sd, "dim": 1})
        else:
            vals = np.unique(X[:, j])
            mapping = {int(val): idx for idx, val in enumerate(vals)}
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            meta.append({"type": "categorical", "vals": vals, "map": mapping, "dim": len(vals)})
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    return Z, meta

def init_params(d_exp, k, C, rng):
    params = []
    for _ in range(C):
        w0 = np.array(0.0, np.float32)
        w = np.zeros(d_exp, np.float32)
        V = (rng.normal(0, 0.01, (d_exp, k))).astype(np.float32)
        params.append([w0, w, V])
    return params

def forward(params, Z, k, C):
    """Return scores (n x C) and cache for backward."""
    n = Z.shape[0]
    scores = np.zeros((n, C), np.float32)
    cache = []
    for c in range(C):
        w0, w, V = params[c]
        lin = w0 + Z @ w
        ZV = Z @ V
        Z_sq = Z * Z
        V_sq = V * V
        ZV_sq = Z_sq @ V_sq
        inter = 0.5 * (np.sum(ZV * ZV, axis=1) - np.sum(ZV_sq, axis=1))
        scores[:, c] = lin + inter
        cache.append((Z, ZV, V))
    return scores, cache

def backward(params, cache, Z, y, scores, k, C, l2):
    n = Z.shape[0]
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    grads = []
    for c in range(C):
        w0, w, V = params[c]
        Z_, ZV, V_ = cache[c]
        g = probs[:, c:c+1]
        gw0 = g.sum()
        gw = Z_.T @ g + l2 * w
        gZV = g * ZV
        gV = Z_.T @ gZV + l2 * V
        grads.append([gw0, gw, gV])
    return grads

def adam_step(params, grads, state, t, lr):
    for c in range(len(params)):
        for i in range(3):
            m, v = state[c][i]
            gr = grads[c][i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            params[c][i] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def accuracy(scores, y):
    return np.mean(np.argmax(scores, axis=1) == y)

def build_lookup_tables(params, meta, k, C):
    """Construct per-feature, per-byte tables for inference."""
    off = 0
    tables = []  # list per class of list per feature of (linear[256], emb[256][k], e_sq[256])
    for c in range(C):
        w0, w, V = params[c]
        class_tables = []
        for j, m in enumerate(meta):
            dim = m["dim"]
            lin_tab = np.zeros(256, np.float32)
            emb_tab = np.zeros((256, k), np.float32)
            e_sq_tab = np.zeros(256, np.float32)
            if m["type"] == "ordinal":
                mu, sd = m["mu"], m["sd"]
                w_j = w[off]
                V_j = V[off]
                for v in range(256):
                    scaled = (v - mu) / sd
                    lin_tab[v] = w_j * scaled
                    emb_tab[v] = V_j * scaled
                    e_sq_tab[v] = np.sum((V_j * scaled) ** 2)
                off += 1
            else:
                mapping = m["map"]
                for v in range(256):
                    if v in mapping:
                        idx = mapping[v]
                        lin_tab[v] = w[off + idx]
                        emb_tab[v] = V[off + idx]
                        e_sq_tab[v] = np.sum(V[off + idx] ** 2)
                off += dim
            class_tables.append((lin_tab, emb_tab, e_sq_tab))
        tables.append((w0, class_tables))
    return tables

def pack_weights(card, tables, k, C):
    d = card["input"]["bytes"]
    magic = 0x464D4C31  # FML1
    header = struct.pack("<4i", magic, d, k, C)
    body = bytearray()
    for c in range(C):
        w0, class_tables = tables[c]
        body += struct.pack("<f", w0)
        for lin_tab, emb_tab, e_sq_tab in class_tables:
            body += lin_tab.astype("<f4").tobytes()
            body += emb_tab.astype("<f4").tobytes()
            body += e_sq_tab.astype("<f4").tobytes()
    return header + body

def expected_size(d, k, C):
    # header 16 bytes + per class: w0 (4) + d * (256*4 + 256*k*4 + 256*4)
    per_class = 4 + d * 256 * (4 + 4*k + 4)
    return 16 + C * per_class

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # Split for validation (last 20% in file order)
    val_start = int(n * (1 - VAL_FRACTION))
    X_train, y_train = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]

    Z_train, meta = expand(card, X_train)
    Z_val, _ = expand(card, X_val)
    d_exp = Z_train.shape[1]

    best_acc = -1.0
    best_params = None
    best_k = None
    rng = np.random.default_rng(SEED)

    for k in GRID["k"]:
        for lr in GRID["lr"]:
            for l2 in GRID["l2"]:
                for batch in GRID["batch"]:
                    for epochs in GRID["epochs"]:
                        params = init_params(d_exp, k, C, rng)
                        state = [[(np.zeros_like(p), np.zeros_like(p)) for p in params[c]] for c in range(C)]
                        t = 0
                        for _ in range(epochs):
                            order = rng.permutation(len(X_train))
                            for s in range(0, len(X_train), batch):
                                idx = order[s:s+batch]
                                z, yy = Z_train[idx], y_train[idx]
                                scores, cache = forward(params, z, k, C)
                                grads = backward(params, cache, z, yy, scores, k, C, l2)
                                t += 1
                                adam_step(params, grads, state, t, lr)
                        val_scores, _ = forward(params, Z_val, k, C)
                        acc = accuracy(val_scores, y_val)
                        if acc > best_acc:
                            best_acc = acc
                            best_params = [ [p.copy() for p in params[c]] for c in range(C) ]
                            best_k = k

    # Retrain on full data with best hyperparameters
    Z_full, meta = expand(card, X)
    params = init_params(d_exp, best_k, C, rng)
    # copy best_params into params
    for c in range(C):
        for i in range(3):
            params[c][i][:] = best_params[c][i]
    state = [[(np.zeros_like(p), np.zeros_like(p)) for p in params[c]] for c in range(C)]
    t = 0
    for _ in range(GRID["epochs"][-1] * 2):  # more epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, GRID["batch"][0]):
            idx = order[s:s+GRID["batch"][0]]
            z, yy = Z_full[idx], y[idx]
            scores, cache = forward(params, z, best_k, C)
            grads = backward(params, cache, z, yy, scores, best_k, C, GRID["l2"][0])
            t += 1
            adam_step(params, grads, state, t, GRID["lr"][0])

    tables = build_lookup_tables(params, meta, best_k, C)
    out = pack_weights(card, tables, best_k, C)
    assert len(out) == expected_size(card["input"]["bytes"], best_k, C)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Weights format: magic 0x464D4C31, d, k, C, then per class:
 *   float w0;
 *   for each feature j=0..d-1:
 *     float linear[256];
 *     float emb[256][k];
 *     float e_sq[256];
 * Output: N records of 1 byte (class index).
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k <= 0 || k > 32) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16 + C * (4 + d * 256 * (4 + 4*k + 4));
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *w0 = (float *)(hd + 4);
    float *class_data[2];
    class_data[0] = w0 + 1;
    class_data[1] = class_data[0] + d * 256 * (1 + k + 1);

    float *S = malloc(C * k * sizeof(float));
    float *linear_sum = malloc(C * sizeof(float));
    float *e_sq_sum = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if (rec_len != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        for (int c = 0; c < C; c++) {
            float *base = class_data[c];
            linear_sum[c] = w0[c];
            for (int f = 0; f < k; f++) S[c * k + f] = 0.0f;
            e_sq_sum[c] = 0.0f;

            for (int j = 0; j < d; j++) {
                float *feat_base = base + j * 256 * (1 + k + 1);
                float *lin_tab = feat_base;
                float *emb_tab = feat_base + 256;
                float *e_sq_tab = emb_tab + 256 * k;
                int v = xi[j];
                linear_sum[c] += lin_tab[v];
                e_sq_sum[c] += e_sq_tab[v];
                for (int f = 0; f < k; f++) S[c * k + f] += emb_tab[v * k + f];
            }
        }

        float best_score = -1e30f; unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float sq_sum = 0.0f;
            for (int f = 0; f < k; f++) {
                float val = S[c * k + f];
                sq_sum += val * val;
            }
            float inter = 0.5f * (sq_sum - e_sq_sum[c]);
            float score = linear_sum[c] + inter;
            if (score > best_score) { best_score = score; best_class = (unsigned char)c; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```