```hypothesis
We propose "label-cluster-linear": a piecewise linear model that partitions the 14-byte input space into K clusters using Hamming distance on raw bytes, then fits an independent logistic regression per cluster. Inference requires only a fast Hamming search (K*d byte comparisons) followed by a single linear-model lookup (like label-linear). With K=8 chosen on the tuning split, we expect accuracy near label-gbdt (0.8664) at instruction cost close to label-linear (719 Ir/item), beating both on the accuracy-cost frontier. Failure would be if clustering does not separate classes well, yielding accuracy below label-linear (0.8524).
```

```python
"""label-cluster-linear: piecewise linear model with Hamming-distance clustering.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_K = [4, 8, 16]  # chosen on tuning split (last 20% of train.in)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encoding(card, X):
    """Return list of encoding matrices E_j (256 x dim_j) and total_dim."""
    enc, dims = [], []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd).astype(np.float32)[:, None]  # (256,1)
            enc.append(E)
            dims.append(1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            dims.append(len(vals))
    return enc, dims

def encode_all(X, enc, dims):
    """Construct dense design matrix Z (n x total_dim)."""
    n = X.shape[0]
    total_dim = sum(dims)
    Z = np.empty((n, total_dim), dtype=np.float32)
    off = 0
    for j, (E, d) in enumerate(zip(enc, dims)):
        Z[:, off:off+d] = E[X[:, j]]
        off += d
    return Z

def hamming_cluster(X, K, rng, max_iter=10):
    """Cluster rows of X (uint8, n x d) into K clusters using Hamming distance.
    Returns prototypes (K x d uint8), assignments (n int32)."""
    n, d = X.shape
    # initialize prototypes with distinct random samples
    idx = rng.choice(n, size=K, replace=False)
    protos = X[idx].copy()
    assign = np.zeros(n, dtype=np.int32)
    for _ in range(max_iter):
        # assign each point to nearest prototype
        for i in range(n):
            best, best_dist = 0, d+1
            xi = X[i]
            for k in range(K):
                dist = np.count_nonzero(xi != protos[k])
                if dist < best_dist:
                    best_dist, best = dist, k
            assign[i] = best
        # update prototypes to mode per feature
        for k in range(K):
            mask = (assign == k)
            if not np.any(mask):
                # reinitialize empty cluster to a random point
                protos[k] = X[rng.integers(n)]
            else:
                for j in range(d):
                    vals = X[mask, j]
                    protos[k, j] = np.bincount(vals).argmax()
    return protos, assign

def train_logreg(Z, y, C, rng, n_samples=None):
    """Train logistic regression on (Z, y) with Adam. Returns W (total_dim, C), b (C)."""
    n, k = Z.shape
    if n == 0:
        return np.zeros((k, C), np.float32), np.zeros(C, np.float32)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n)) if n_samples is None else min(MAX_EPOCHS, math.ceil(SAMPLES / n_samples))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            # gradients
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params[0], params[1]

def predict_cluster(X, protos, enc, dims, Ws, bs, C):
    """Predict using prototypes and per-cluster linear models."""
    n, d = X.shape
    # assign to nearest prototype
    assign = np.zeros(n, dtype=np.int32)
    for i in range(n):
        best, best_dist = 0, d+1
        xi = X[i]
        for k in range(len(protos)):
            dist = np.count_nonzero(xi != protos[k])
            if dist < best_dist:
                best_dist, best = dist, k
        assign[i] = best
    # compute predictions per cluster
    preds = np.zeros(n, dtype=np.int64)
    for k in range(len(protos)):
        mask = (assign == k)
        if not np.any(mask):
            continue
        Zk = encode_all(X[mask], enc, dims)
        logits = Zk @ Ws[k] + bs[k]
        preds[mask] = logits.argmax(axis=1)
    return preds

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # Build global encoding on ALL training data (used for final model)
    enc, dims = build_encoding(card, X)
    Z_all = encode_all(X, enc, dims)

    # Split for tuning: last 20% in file order
    tune_size = int(0.2 * n)
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    X_train, y_train = X[train_idx], y[train_idx]
    Z_train = Z_all[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    rng_master = np.random.default_rng(SEED)
    best_K, best_acc = CANDIDATE_K[0], -1.0

    for K in CANDIDATE_K:
        rng = np.random.default_rng(rng_master.integers(2**32))
        # Cluster on training subset
        protos, assign_train = hamming_cluster(X_train, K, rng)
        # Train per-cluster models on training subset
        Ws, bs = [], []
        for k in range(K):
            mask = (assign_train == k)
            if np.any(mask):
                Wk, bk = train_logreg(Z_train[mask], y_train[mask], C, rng)
            else:
                Wk, bk = np.zeros((Z_train.shape[1], C), np.float32), np.zeros(C, np.float32)
            Ws.append(Wk); bs.append(bk)
        # Evaluate on tuning set
        preds_tune = predict_cluster(X_tune, protos, enc, dims, Ws, bs, C)
        acc = (preds_tune == y_tune).mean()
        if acc > best_acc:
            best_acc, best_K = acc, K

    # Final training on ALL data with best_K
    rng = np.random.default_rng(rng_master.integers(2**32))
    protos_final, assign_all = hamming_cluster(X, best_K, rng)
    Ws_final, bs_final = [], []
    for k in range(best_K):
        mask = (assign_all == k)
        if np.any(mask):
            Wk, bk = train_logreg(Z_all[mask], y[mask], C, rng)
        else:
            Wk, bk = np.zeros((Z_all.shape[1], C), np.float32), np.zeros(C, np.float32)
        Ws_final.append(Wk); bs_final.append(bk)

    # Precompute lookup tables T_k[j][v] = E_j[v] @ Wk_j for each cluster
    # Wk is (total_dim, C); we need to slice per feature.
    T_clusters = []
    for k in range(best_K):
        Tk = np.zeros((d, 256, C), dtype=np.float32)
        off = 0
        for j, (E, dim_j) in enumerate(zip(enc, dims)):
            Wk_j = Ws_final[k][off:off+dim_j]  # (dim_j, C)
            Tk[j] = E @ Wk_j  # (256, C)
            off += dim_j
        T_clusters.append(Tk)

    # Write weights.bin
    # Format: magic(0x434C5553), d, K, C, prototypes(K*d bytes), T_0, T_1, ..., T_{K-1}, b_0, b_1, ..., b_{K-1}
    magic = 0x434C5553  # 'CLUS'
    header = struct.pack("<4i", magic, d, best_K, C)
    protos_bytes = protos_final.astype(np.uint8).tobytes()
    T_bytes = b"".join(Tk.astype("<f4").tobytes() for Tk in T_clusters)
    b_bytes = b"".join(bk.astype("<f4").tobytes() for bk in bs_final)
    out = header + protos_bytes + T_bytes + b_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cluster-linear inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0 or 1). */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)w;
    if (hd[0] != 0x434C5553) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad header\n"); return 3; }
    long proto_bytes = (long)K * d;
    long T_bytes = (long)K * d * 256 * C * 4;
    long b_bytes = (long)K * C * 4;
    if (nw != 16 + proto_bytes + T_bytes + b_bytes) {
        fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, 16+proto_bytes+T_bytes+b_bytes);
        return 3;
    }
    unsigned char *protos = w + 16;
    float *T = (float *)(w + 16 + proto_bytes);
    float *b = (float *)(w + 16 + proto_bytes + T_bytes);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* find nearest prototype by Hamming distance */
        int best_k = 0, best_dist = d + 1;
        for (int kk = 0; kk < K; kk++) {
            int dist = 0;
            const unsigned char *p = protos + (long)kk * d;
            for (int j = 0; j < d; j++) if (xi[j] != p[j]) dist++;
            if (dist < best_dist) { best_dist = dist; best_k = kk; }
        }
        /* compute scores for chosen cluster */
        for (int c = 0; c < C; c++) scores[c] = b[(long)best_k * C + c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)best_k * d * 256 * C) + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```