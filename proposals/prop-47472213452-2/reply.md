```hypothesis
Factorization Machine (FM) with embeddings for categorical features and continuous ordinal features.
FM captures pairwise interactions via low-rank embeddings, which suits tabular data with mixed types.
It should beat label-linear (0.8524) by modeling interactions, while being faster/lighter than GBDT/MLP.
If dev accuracy ≤ 0.855, the approach fails to justify its complexity.
```

```python
"""Factorization Machine for tabular classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D3132, d, K, types[14], ordinal mean/std, linear weights, embeddings, bias."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = {
    "K": [4, 8, 16],
    "lr": [1e-3, 3e-3],
    "epochs": [20, 30],
    "L2": [1e-4, 1e-3],
}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4 : i + 4 + k])
        i += 4 + k
    return out


def train_eval(X_tr, y_tr, X_te, y_te, types, ordinal_idx, means, stds, K, lr, epochs, L2):
    n_tr, d = X_tr.shape
    rng = np.random.default_rng(SEED)

    # Compute flat sizes and offsets
    linear_size = 0
    emb_size = 0
    lin_offsets = []
    emb_offsets = []
    for t in types:
        lin_offsets.append(linear_size)
        emb_offsets.append(emb_size)
        if t == "ordinal":
            linear_size += 1
            emb_size += K
        else:
            linear_size += 256
            emb_size += 256 * K

    W_lin = rng.normal(0, 0.01, linear_size).astype(np.float32)
    W_emb = rng.normal(0, 0.01, emb_size).astype(np.float32)
    bias = np.array(0.0, dtype=np.float32)

    m_lin = np.zeros_like(W_lin)
    v_lin = np.zeros_like(W_lin)
    m_emb = np.zeros_like(W_emb)
    v_emb = np.zeros_like(W_emb)
    m_bias = 0.0
    v_bias = 0.0
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s : s + BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            bs = xb.shape[0]

            linear_sum = np.full(bs, bias, dtype=np.float32)
            sum_v = np.zeros((bs, K), dtype=np.float32)
            sum_v_sq = np.zeros((bs, K), dtype=np.float32)

            for f_idx, f_type in enumerate(types):
                lo = lin_offsets[f_idx]
                eo = emb_offsets[f_idx]
                if f_type == "ordinal":
                    oi = ordinal_idx.index(f_idx)
                    mu = means[oi]
                    sd = stds[oi]
                    vals = xb[:, f_idx].astype(np.float32)
                    x_norm = (vals - mu) / sd
                    linear_sum += x_norm * W_lin[lo]
                    v_vec = W_emb[eo : eo + K]
                    sum_v += x_norm[:, None] * v_vec[None, :]
                    sum_v_sq += (x_norm[:, None] ** 2) * (v_vec[None, :] ** 2)
                else:
                    cats = xb[:, f_idx]
                    linear_sum += W_lin[lo + cats]
                    emb_mat = W_emb[eo : eo + 256 * K].reshape(256, K)
                    v = emb_mat[cats]
                    sum_v += v
                    sum_v_sq += v * v

            interaction = 0.5 * (np.sum(sum_v * sum_v, axis=1) - np.sum(sum_v_sq, axis=1))
            scores = linear_sum + interaction

            y_scores = yb * scores
            sig = 1.0 / (1.0 + np.exp(y_scores))
            grad_score = -yb * sig

            grad_bias = np.sum(grad_score)
            grad_lin = np.zeros_like(W_lin)
            grad_emb = np.zeros_like(W_emb)

            grad_sum_v = grad_score[:, None] * sum_v
            grad_sum_v_sq = -0.5 * grad_score[:, None]

            for f_idx, f_type in enumerate(types):
                lo = lin_offsets[f_idx]
                eo = emb_offsets[f_idx]
                if f_type == "ordinal":
                    oi = ordinal_idx.index(f_idx)
                    mu = means[oi]
                    sd = stds[oi]
                    vals = xb[:, f_idx].astype(np.float32)
                    x_norm = (vals - mu) / sd
                    grad_lin[lo] += np.sum(grad_score * x_norm)
                    v_vec = W_emb[eo : eo + K]
                    grad_v = np.sum(
                        x_norm[:, None] * grad_sum_v
                        + 2 * (x_norm[:, None] ** 2) * v_vec[None, :] * grad_sum_v_sq,
                        axis=0,
                    )
                    grad_emb[eo : eo + K] += grad_v
                else:
                    cats = xb[:, f_idx]
                    np.add.at(grad_lin, lo + cats, grad_score)
                    emb_mat = W_emb[eo : eo + 256 * K].reshape(256, K)
                    grad_v_mat = grad_sum_v + 2 * emb_mat[cats] * grad_sum_v_sq
                    np.add.at(grad_emb.reshape(-1, K), cats, grad_v_mat)

            grad_lin += L2 * W_lin
            grad_emb += L2 * W_emb

            t += 1
            m_lin = 0.9 * m_lin + 0.1 * grad_lin
            v_lin = 0.999 * v_lin + 0.001 * grad_lin * grad_lin
            W_lin -= lr * (m_lin / (1 - 0.9**t)) / (np.sqrt(v_lin / (1 - 0.999**t)) + 1e-8)

            m_emb = 0.9 * m_emb + 0.1 * grad_emb
            v_emb = 0.999 * v_emb + 0.001 * grad_emb * grad_emb
            W_emb -= lr * (m_emb / (1 - 0.9**t)) / (np.sqrt(v_emb / (1 - 0.999**t)) + 1e-8)

            m_bias = 0.9 * m_bias + 0.1 * grad_bias
            v_bias = 0.999 * v_bias + 0.001 * grad_bias * grad_bias
            bias -= lr * (m_bias / (1 - 0.9**t)) / (np.sqrt(v_bias / (1 - 0.999**t)) + 1e-8)

    # Evaluate on tune set
    n_te = X_te.shape[0]
    linear_sum = np.full(n_te, bias, dtype=np.float32)
    sum_v = np.zeros((n_te, K), dtype=np.float32)
    sum_v_sq = np.zeros((n_te, K), dtype=np.float32)
    for f_idx, f_type in enumerate(types):
        lo = lin_offsets[f_idx]
        eo = emb_offsets[f_idx]
        if f_type == "ordinal":
            oi = ordinal_idx.index(f_idx)
            mu = means[oi]
            sd = stds[oi]
            vals = X_te[:, f_idx].astype(np.float32)
            x_norm = (vals - mu) / sd
            linear_sum += x_norm * W_lin[lo]
            v_vec = W_emb[eo : eo + K]
            sum_v += x_norm[:, None] * v_vec[None, :]
            sum_v_sq += (x_norm[:, None] ** 2) * (v_vec[None, :] ** 2)
        else:
            cats = X_te[:, f_idx]
            linear_sum += W_lin[lo + cats]
            emb_mat = W_emb[eo : eo + 256 * K].reshape(256, K)
            v = emb_mat[cats]
            sum_v += v
            sum_v_sq += v * v
    interaction = 0.5 * (np.sum(sum_v * sum_v, axis=1) - np.sum(sum_v_sq, axis=1))
    scores = linear_sum + interaction
    preds = (scores > 0).astype(np.int64)
    acc = np.mean(preds == (y_te == 1))
    return acc, (W_lin, W_emb, bias)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    y_bin = 2 * y - 1  # -1, 1

    n, d = X.shape
    types = card["input"]["types"]
    ordinal_idx = [i for i, t in enumerate(types) if t == "ordinal"]
    categorical_idx = [i for i, t in enumerate(types) if t == "categorical"]

    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y_bin[:split], y_bin[split:]

    # Compute normalization on training split
    means = np.zeros(len(ordinal_idx), dtype=np.float32)
    stds = np.zeros(len(ordinal_idx), dtype=np.float32)
    for idx, j in enumerate(ordinal_idx):
        vals = X_train[:, j].astype(np.float32)
        mu = vals.mean()
        sd = vals.std()
        if sd == 0:
            sd = 1.0
        means[idx] = mu
        stds[idx] = sd

    best_acc = -1.0
    best_params = None
    best_model = None

    for K in GRID["K"]:
        for lr in GRID["lr"]:
            for epochs in GRID["epochs"]:
                for L2 in GRID["L2"]:
                    print(f"Trying K={K} lr={lr} epochs={epochs} L2={L2}", file=sys.stderr)
                    acc, model = train_eval(X_train, y_train, X_tune, y_tune, types, ordinal_idx, means, stds, K, lr, epochs, L2)
                    print(f"  tune acc={acc:.4f}", file=sys.stderr)
                    if acc > best_acc:
                        best_acc = acc
                        best_params = (K, lr, epochs, L2)
                        best_model = model

    print(f"Best params: {best_params}, acc={best_acc:.4f}", file=sys.stderr)
    K, lr, epochs, L2 = best_params

    # Retrain on full data
    means_full = np.zeros(len(ordinal_idx), dtype=np.float32)
    stds_full = np.zeros(len(ordinal_idx), dtype=np.float32)
    for idx, j in enumerate(ordinal_idx):
        vals = X[:, j].astype(np.float32)
        mu = vals.mean()
        sd = vals.std()
        if sd == 0:
            sd = 1.0
        means_full[idx] = mu
        stds_full[idx] = sd

    _, (W_lin, W_emb, bias) = train_eval(X, y_bin, X[:1], y_bin[:1], types, ordinal_idx, means_full, stds_full, K, lr, epochs, L2)

    # Write weights.bin
    # Layout:
    # uint32 magic (0x464D3132)
    # int32 d
    # int32 K
    # uint8 types[d] (0=ordinal, 1=categorical)
    # For each ordinal feature (in feature order): float32 mean, float32 std
    # For each feature in order:
    #   if ordinal: float32 linear_weight
    #   else: 256 float32 linear_weights
    # For each feature in order:
    #   if ordinal: K float32 embeddings
    #   else: 256*K float32 embeddings
    # float32 bias

    type_bytes = bytearray()
    for t in types:
        type_bytes.append(0 if t == "ordinal" else 1)

    # Compute offsets for validation
    linear_size = sum(1 if t == "ordinal" else 256 for t in types)
    emb_size = sum(K if t == "ordinal" else 256 * K for t in types)
    total_floats = 2 * len(ordinal_idx) + linear_size + emb_size + 1
    expected_bytes = 4 + 4 + 4 + d + 4 * total_floats

    out = bytearray()
    out += struct.pack("<I", 0x464D3132)
    out += struct.pack("<i", d)
    out += struct.pack("<i", K)
    out += type_bytes
    for oi in range(len(ordinal_idx)):
        out += struct.pack("<ff", means_full[oi], stds_full[oi])
    for f_idx, t in enumerate(types):
        lo = sum(1 if types[i] == "ordinal" else 256 for i in range(f_idx))
        if t == "ordinal":
            out += struct.pack("<f", W_lin[lo])
        else:
            out += W_lin[lo : lo + 256].astype("<f4").tobytes()
    for f_idx, t in enumerate(types):
        eo = sum(K if types[i] == "ordinal" else 256 * K for i in range(f_idx))
        if t == "ordinal":
            out += W_emb[eo : eo + K].astype("<f4").tobytes()
        else:
            out += W_emb[eo : eo + 256 * K].astype("<f4").tobytes()
    out += struct.pack("<f", bias)

    assert len(out) == expected_bytes, f"Size mismatch: {len(out)} vs {expected_bytes}"
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for tabular classification.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0/1). */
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *xb = N ? slurp(argv[2], &nx) : NULL;

    const unsigned char *ptr = wb;
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t magic = ptr[0] | (ptr[1]<<8) | (ptr[2]<<16) | ((uint32_t)ptr[3]<<24);
    if (magic != 0x464D3132) { fprintf(stderr, "bad magic\n"); return 3; }
    ptr += 4;

    int32_t d = *(int32_t*)ptr; ptr += 4;
    int32_t K = *(int32_t*)ptr; ptr += 4;

    if (d != 14 || K <= 0 || K > 32) { fprintf(stderr, "bad d or K\n"); return 3; }

    unsigned char types[14];
    memcpy(types, ptr, d); ptr += d;

    // Count ordinal features and compute expected size
    int n_ord = 0;
    for (int i = 0; i < d; i++) if (types[i] == 0) n_ord++;
    long expected_floats = 2L * n_ord; // mean, std per ordinal
    long linear_size = 0, emb_size = 0;
    for (int i = 0; i < d; i++) {
        if (types[i] == 0) { linear_size += 1; emb_size += K; }
        else { linear_size += 256; emb_size += 256 * K; }
    }
    expected_floats += linear_size + emb_size + 1; // +1 for bias
    long expected_bytes = 4 + 4 + 4 + d + 4 * expected_floats;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected_bytes); return 3; }

    // Read ordinal mean/std
    float *ord_mean = malloc(n_ord * sizeof(float));
    float *ord_std = malloc(n_ord * sizeof(float));
    for (int i = 0; i < n_ord; i++) {
        ord_mean[i] = *(float*)ptr; ptr += 4;
        ord_std[i] = *(float*)ptr; ptr += 4;
    }

    // Read linear weights
    float *lin = malloc(linear_size * sizeof(float));
    memcpy(lin, ptr, linear_size * 4); ptr += linear_size * 4;

    // Read embeddings
    float *emb = malloc(emb_size * sizeof(float));
    memcpy(emb, ptr, emb_size * 4); ptr += emb_size * 4;

    // Read bias
    float bias = *(float*)ptr;

    // Precompute offsets for linear and embedding arrays
    int lin_off[14], emb_off[14];
    int lo = 0, eo = 0;
    for (int i = 0; i < d; i++) {
        lin_off[i] = lo;
        emb_off[i] = eo;
        if (types[i] == 0) { lo += 1; eo += K; }
        else { lo += 256; eo += 256 * K; }
    }

    float *sum_v = malloc(K * sizeof(float));
    float *sum_v_sq = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xb, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear_sum = bias;
        memset(sum_v, 0, K * sizeof(float));
        memset(sum_v_sq, 0, K * sizeof(float));

        int ord_ptr = 0;
        for (int f = 0; f < d; f++) {
            if (types[f] == 0) { // ordinal
                float x_norm = (xi[f] - ord_mean[ord_ptr]) / ord_std[ord_ptr];
                ord_ptr++;
                linear_sum += x_norm * lin[lin_off[f]];
                const float *v = emb + emb_off[f];
                for (int u = 0; u < K; u++) {
                    float t = x_norm * v[u];
                    sum_v[u] += t;
                    sum_v_sq[u] += t * t;
                }
            } else { // categorical
                int cat = xi[f];
                linear_sum += lin[lin_off[f] + cat];
                const float *v = emb + emb_off[f] + cat * K;
                for (int u = 0; u < K; u++) {
                    float t = v[u];
                    sum_v[u] += t;
                    sum_v_sq[u] += t * t;
                }
            }
        }

        float interaction = 0.0f;
        for (int u = 0; u < K; u++) interaction += sum_v[u] * sum_v[u] - sum_v_sq[u];
        interaction *= 0.5f;

        float score = linear_sum + interaction;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    return 0;
}
```