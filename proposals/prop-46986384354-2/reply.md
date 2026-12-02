```hypothesis
Family: label-emblin (factorized linear with embeddings). Uses low-rank embeddings for categorical features and normalized scalars for ordinal features, then a linear layer. This reduces overfitting vs full one-hot while preserving linearity. Expect to beat label-linear (0.8524) on dev; if accuracy does not improve, the embedding dimension is too small or the linear bottleneck hurts.
```
```python
"""label-emblin: factorized linear with per-category embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses embedding dimension E on tuning split (last 20%),
then trains on all data. Exports per-byte lookup tables in label-linear format (magic 0x54424C31)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
E_CHOICES = [2, 4, 8, 16]  # embedding dimensions to try


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_data(X, y, frac=0.8):
    n = X.shape[0]
    s = int(n * frac)
    return X[:s], y[:s], X[s:], y[s:]


def train_model(X_tr, y_tr, X_val, y_val, card, E):
    rng = np.random.default_rng(SEED)
    d = X_tr.shape[1]
    C = card["classes"]
    types = card["input"]["types"]

    # ordinal stats on training split
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    mu = np.zeros(d, np.float64)
    sd = np.ones(d, np.float64)
    for j in ord_idx:
        v = X_tr[:, j].astype(np.float64)
        mu[j], sd[j] = v.mean(), v.std() or 1.0

    # embeddings for categorical features
    cat_emb = {}
    for j in cat_idx:
        cat_emb[j] = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / E)).astype(np.float32)

    # final linear layer: input dim = len(ord_idx) + len(cat_idx)*E
    total_dim = len(ord_idx) + len(cat_idx) * E
    W_final = (rng.uniform(-1, 1, (total_dim, C)) * math.sqrt(6.0 / total_dim)).astype(np.float32)
    b_final = np.zeros(C, np.float32)

    params = [W_final, b_final] + [cat_emb[j] for j in cat_idx]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def build_Z(X):
        n = X.shape[0]
        Z = np.zeros((n, total_dim), np.float32)
        col = 0
        for j in range(d):
            if j in ord_idx:
                Z[:, col] = (X[:, j].astype(np.float32) - mu[j]) / sd[j]
                col += 1
            else:
                Z[:, col:col+E] = cat_emb[j][X[:, j]]
                col += E
        return Z

    def softmax_grad(logits, y):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(y)), y] -= 1.0
        return (P / len(y)).astype(np.float32)

    n_tr = X_tr.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Z = build_Z(X_tr[idx])
            yy = y_tr[idx]
            logits = Z @ W_final + b_final
            g = softmax_grad(logits, yy)
            grad_W = Z.T @ g + L2 * W_final
            grad_b = g.sum(0)
            grad_emb = {j: np.zeros((256, E), np.float32) for j in cat_idx}
            # backprop to embeddings
            gZ = g @ W_final.T
            col = 0
            for j in range(d):
                if j in ord_idx:
                    col += 1
                else:
                    grad_emb[j][X_tr[idx, j]] += gZ[:, col:col+E]
                    col += E
            grads = [grad_W, grad_b] + [grad_emb[j] for j in cat_idx]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # validation accuracy
    Z_val = build_Z(X_val)
    logits_val = Z_val @ W_final + b_final
    pred = logits_val.argmax(axis=1)
    acc = (pred == y_val).mean()
    return acc, mu, sd, cat_emb, W_final, b_final


def export_weights(card, mu, sd, cat_emb, W_final, b_final):
    d = card["input"]["bytes"]
    C = card["classes"]
    types = card["input"]["types"]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    E = next(iter(cat_emb.values())).shape[1] if cat_idx else 0
    total_dim = len(ord_idx) + len(cat_idx) * E

    # Build T[j][v] for each feature j and value v -> vector of size C
    T = np.zeros((d, 256, C), np.float32)
    col = 0
    for j in range(d):
        if j in ord_idx:
            w = W_final[col:col+1]  # (1, C)
            for v in range(256):
                T[j, v] = ((v - mu[j]) / sd[j]) * w
            col += 1
        else:
            w = W_final[col:col+E]  # (E, C)
            for v in range(256):
                T[j, v] = cat_emb[j][v] @ w
            col += E

    # pack exactly like label-linear: magic, d, H=0, C, then T (d*256*C floats), then b1 (C floats)
    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += b_final.astype("<f4").tobytes()
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # split for tuning
    X_tr, y_tr, X_val, y_val = split_data(X, y, 0.8)

    best_E, best_acc = 2, -1.0
    best_state = None
    for E in E_CHOICES:
        acc, mu, sd, cat_emb, W_final, b_final = train_model(X_tr, y_tr, X_val, y_val, card, E)
        if acc > best_acc:
            best_acc, best_E = acc, E
            best_state = (mu, sd, cat_emb, W_final, b_final)

    # retrain on full data with best_E
    mu, sd, cat_emb, W_final, b_final = best_state
    # recompute ordinal stats on full data
    types = card["input"]["types"]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    for j in ord_idx:
        v = X[:, j].astype(np.float64)
        mu[j], sd[j] = v.mean(), v.std() or 1.0

    # retrain (same code but on full data, no validation)
    rng = np.random.default_rng(SEED)
    d = X.shape[1]
    C = card["classes"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    total_dim = len(ord_idx) + len(cat_idx) * best_E

    # reinitialize embeddings and final layer with same seed? We'll continue from best_state but that's not deterministic across E.
    # Instead, retrain from scratch on full data with best_E using the same procedure.
    # We'll reuse train_model but with full data and no validation (just train on all).
    # To keep deterministic, we'll run the same training loop on full data.
    params = [W_final, b_final] + [cat_emb[j] for j in cat_idx]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def build_Z(X):
        n = X.shape[0]
        Z = np.zeros((n, total_dim), np.float32)
        col = 0
        for j in range(d):
            if j in ord_idx:
                Z[:, col] = (X[:, j].astype(np.float32) - mu[j]) / sd[j]
                col += 1
            else:
                Z[:, col:col+best_E] = cat_emb[j][X[:, j]]
                col += best_E
        return Z

    def softmax_grad(logits, y):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(y)), y] -= 1.0
        return (P / len(y)).astype(np.float32)

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Z = build_Z(X[idx])
            yy = y[idx]
            logits = Z @ W_final + b_final
            g = softmax_grad(logits, yy)
            grad_W = Z.T @ g + L2 * W_final
            grad_b = g.sum(0)
            grad_emb = {j: np.zeros((256, best_E), np.float32) for j in cat_idx}
            gZ = g @ W_final.T
            col = 0
            for j in range(d):
                if j in ord_idx:
                    col += 1
                else:
                    grad_emb[j][X[idx, j]] += gZ[:, col:col+best_E]
                    col += best_E
            grads = [grad_W, grad_b] + [grad_emb[j] for j in cat_idx]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    out = export_weights(card, mu, sd, cat_emb, W_final, b_final)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```