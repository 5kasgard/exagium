```hypothesis
Family: label-emb (embedding + linear). Categorical features get learned embeddings (size E), ordinal features are z-scored; a single linear layer predicts the class. This captures categorical similarities better than one-hot linear while staying faster than an MLP. If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-linear significantly, the approach fails.
```

```python
"""label-emb: embedding + linear for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (tuned on the last 20% of train.in)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
EMBEDDING_SIZES = [4, 8, 16]  # tried on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_data(X, y, tune_frac=0.2):
    n = X.shape[0]
    split = int(n * (1 - tune_frac))
    return X[:split], y[:split], X[split:], y[split:]


def zscore_params(X_ord):
    mu = X_ord.mean(axis=0)
    sd = X_ord.std(axis=0)
    sd[sd == 0] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def build_feature_vector(X, cat_idx, ord_idx, ord_mu, ord_sd, embeddings, E):
    """Convert raw byte matrix to dense feature matrix (n, total_dim)."""
    n = X.shape[0]
    n_cat = len(cat_idx)
    n_ord = len(ord_idx)
    total_dim = n_cat * E + n_ord
    Z = np.empty((n, total_dim), dtype=np.float32)
    col = 0
    for j in cat_idx:
        vals = X[:, j]  # (n,) uint8
        # embeddings[j] is (256, E)
        Z[:, col:col+E] = embeddings[j][vals]
        col += E
    for j in ord_idx:
        Z[:, col] = (X[:, j].astype(np.float32) - ord_mu[j]) / ord_sd[j]
        col += 1
    return Z


def train_model(X_tr, y_tr, X_val, y_val, cat_idx, ord_idx, ord_mu, ord_sd, E, C, seed):
    rng = np.random.default_rng(seed)
    n_tr = X_tr.shape[0]
    n_cat = len(cat_idx)
    n_ord = len(ord_idx)
    total_dim = n_cat * E + n_ord

    # Initialize embeddings: one per categorical feature, each (256, E)
    embeddings = {}
    for j in cat_idx:
        embeddings[j] = (rng.normal(0, 1/math.sqrt(E), (256, E))).astype(np.float32)

    # Linear layer
    W = (rng.normal(0, math.sqrt(2.0/total_dim), (total_dim, C))).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    # Adam state
    params = [W, b] + [embeddings[j] for j in cat_idx]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Slices of W for each categorical feature
    cat_slices = {}
    col = 0
    for j in cat_idx:
        cat_slices[j] = slice(col, col+E)
        col += E
    ord_slice = slice(col, col+n_ord)

    def forward_backward(Z, y_batch):
        # Z: (batch, total_dim)
        logits = Z @ W + b  # (batch, C)
        max_logit = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logit)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # gradient of cross-entropy
        dlogits = probs.copy()
        dlogits[np.arange(len(y_batch)), y_batch] -= 1.0
        dlogits /= len(y_batch)  # (batch, C)

        # gradients for linear layer
        grad_W = Z.T @ dlogits + L2 * W
        grad_b = dlogits.sum(axis=0)

        # gradients for embeddings
        grad_emb = {}
        for j in cat_idx:
            sl = cat_slices[j]
            # dlogits @ W[sl].T  -> (batch, E)
            grad_emb_j = dlogits @ W[sl].T
            grad_emb[j] = np.zeros((256, E), dtype=np.float32)
            np.add.at(grad_emb[j], X_tr_batch[:, j], grad_emb_j)

        return grad_W, grad_b, grad_emb

    best_val_acc = -1.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            X_tr_batch = X_tr[idx]
            y_tr_batch = y_tr[idx]
            Z_batch = build_feature_vector(X_tr_batch, cat_idx, ord_idx, ord_mu, ord_sd, embeddings, E)
            grad_W, grad_b, grad_emb = forward_backward(Z_batch, y_tr_batch)

            t += 1
            # Update linear weights
            for i, (p, gr) in enumerate(zip([W, b], [grad_W, grad_b])):
                m[i] = beta1 * m[i] + (1-beta1) * gr
                v[i] = beta2 * v[i] + (1-beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # Update embeddings
            for k, j in enumerate(cat_idx):
                i = 2 + k
                gr = grad_emb[j]
                m[i] = beta1 * m[i] + (1-beta1) * gr
                v[i] = beta2 * v[i] + (1-beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                embeddings[j] -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        Z_val = build_feature_vector(X_val, cat_idx, ord_idx, ord_mu, ord_sd, embeddings, E)
        logits_val = Z_val @ W + b
        preds = logits_val.argmax(axis=1)
        val_acc = (preds == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Deep copy
            best_params = (W.copy(), b.copy(), {j: embeddings[j].copy() for j in cat_idx})

    return best_params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    d = card["input"]["bytes"]

    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]

    # Split for tuning (last 20% in file order)
    X_tr, y_tr, X_val, y_val = split_data(X, y, 0.2)

    # Ordinal stats on training split only
    ord_mu, ord_sd = zscore_params(X_tr[:, ord_idx]) if ord_idx else (np.array([]), np.array([]))
    # Extend to full feature index space for easy access
    full_mu = np.zeros(d, dtype=np.float32)
    full_sd = np.ones(d, dtype=np.float32)
    for idx, j in enumerate(ord_idx):
        full_mu[j] = ord_mu[idx]
        full_sd[j] = ord_sd[idx]

    # Grid search over embedding size on tuning split
    best_E = EMBEDDING_SIZES[0]
    best_val_acc = -1.0
    best_model = None
    for idx, E in enumerate(EMBEDDING_SIZES):
        model, val_acc = train_model(X_tr, y_tr, X_val, y_val, cat_idx, ord_idx, full_mu, full_sd, E, C, SEED + idx)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_E = E
            best_model = model

    # Retrain on full data with best_E
    full_mu_all, full_sd_all = zscore_params(X[:, ord_idx]) if ord_idx else (np.array([]), np.array([]))
    full_mu_final = np.zeros(d, dtype=np.float32)
    full_sd_final = np.ones(d, dtype=np.float32)
    for idx, j in enumerate(ord_idx):
        full_mu_final[j] = full_mu_all[idx]
        full_sd_final[j] = full_sd_all[idx]

    final_model, _ = train_model(X, y, X, y, cat_idx, ord_idx, full_mu_final, full_sd_final, best_E, C, SEED)
    W_final, b_final, emb_final = final_model

    # Serialize weights
    # Header: magic, d, E, C, num_cat, num_ord
    magic = 0x454D424C  # "LBME"
    num_cat = len(cat_idx)
    num_ord = len(ord_idx)
    total_dim = num_cat * best_E + num_ord
    header = struct.pack("<6I", magic, d, best_E, C, num_cat, num_ord)

    # Feature specs and embeddings
    feat_bytes = bytearray()
    for j in range(d):
        if j in cat_idx:
            feat_bytes.append(1)  # categorical
            # embeddings for this feature: (256, E) row-major float32
            feat_bytes += emb_final[j].astype("<f4").tobytes()
        else:
            feat_bytes.append(0)  # ordinal
            feat_bytes += struct.pack("<2f", full_mu_final[j], full_sd_final[j])

    # Linear weights and bias
    linear_bytes = W_final.astype("<f4").tobytes() + b_final.astype("<f4").tobytes()

    out = header + feat_bytes + linear_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class index per record. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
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
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t *hdr = (uint32_t*)wb;
    if (hdr[0] != 0x454D424C) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], E = hdr[2], C = hdr[3], num_cat = hdr[4], num_ord = hdr[5];
    if (C < 1 || C > 256 || d != num_cat + num_ord) { fprintf(stderr, "bad header\n"); return 3; }

    const unsigned char *p = wb + 24;
    // Feature info: for each of d features, one byte type then data
    int cat_indices[16]; // max 14 features
    int ord_indices[16];
    float *ord_mu = malloc(d * sizeof(float));
    float *ord_sd = malloc(d * sizeof(float));
    float **cat_emb = malloc(num_cat * sizeof(float*));
    int cat_ptr = 0, ord_ptr = 0;
    for (int j = 0; j < d; j++) {
        uint8_t type = *p++;
        if (type == 1) { // categorical
            cat_indices[cat_ptr] = j;
            cat_emb[cat_ptr] = (float*)p;
            p += 256 * E * sizeof(float);
            cat_ptr++;
        } else { // ordinal
            ord_indices[ord_ptr] = j;
            ord_mu[j] = *(float*)p; p += 4;
            ord_sd[j] = *(float*)p; p += 4;
            ord_ptr++;
        }
    }
    // Linear weights and bias
    int total_dim = num_cat * E + num_ord;
    float *W = (float*)p; p += total_dim * C * sizeof(float);
    float *b = (float*)p; p += C * sizeof(float);
    if (p != wb + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(total_dim * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int col = 0;
        // Categorical embeddings
        for (int c = 0; c < num_cat; c++) {
            int j = cat_indices[c];
            uint8_t v = xi[j];
            const float *emb = cat_emb[c] + (size_t)v * E;
            memcpy(feat + col, emb, E * sizeof(float));
            col += E;
        }
        // Ordinal z-scored
        for (int o = 0; o < num_ord; o++) {
            int j = ord_indices[o];
            feat[col++] = (xi[j] - ord_mu[j]) / ord_sd[j];
        }

        // Logits
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < total_dim; f++)
                sum += feat[f] * W[(size_t)f * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```