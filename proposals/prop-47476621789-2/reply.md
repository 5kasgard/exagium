```hypothesis
We propose a Factorization Machine (FM) with low-rank embeddings (k=4) for pairwise feature interactions. The Adult dataset mixes categorical and ordinal features; FM captures interactions efficiently, improving over linear logistic regression. If dev accuracy does not exceed label-linear's 0.8524 or inference cost is not competitive, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (tuned on last 20% of train.in)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K_CANDIDATES = [2, 4, 8]
LR_CANDIDATES = [1e-3, 3e-3, 1e-2]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def train_fm(X, y, card, k, lr, l2, batch, max_epochs, seed, val_frac=0.2):
    """Train FM on given data, return validation accuracy and compact parameters."""
    n, d = X.shape
    C = card["classes"]
    types = card["input"]["types"]
    val_size = int(n * val_frac)
    tr_idx = np.arange(n - val_size)
    va_idx = np.arange(n - val_size, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_va, y_va = X[va_idx], y[va_idx]
    n_tr = X_tr.shape[0]

    # Feature statistics
    mu = np.zeros(d, np.float64)
    sd = np.ones(d, np.float64)
    seen_cats = [set() for _ in range(d)]
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X_tr[:, j].astype(np.float64)
            mu[j] = v.mean()
            sd[j] = v.std() or 1.0
        else:
            seen_cats[j] = set(np.unique(X_tr[:, j]))

    # Compact parameters
    rng = np.random.default_rng(seed)
    # ordinal: linear_weight[d_ord][C], embed_vector[d_ord][k]
    # categorical: linear_cat[d][256][C], embed_cat[d][256][k]
    linear_ord = np.zeros((d, C), np.float32)
    embed_ord = np.zeros((d, k), np.float32)
    linear_cat = np.zeros((d, 256, C), np.float32)
    embed_cat = np.zeros((d, 256, k), np.float32)
    bias = np.zeros(C, np.float32)

    # Initialize embeddings small
    for j in range(d):
        if types[j] == "ordinal":
            embed_ord[j] = rng.normal(0, 0.01, k).astype(np.float32)
        else:
            for v in seen_cats[j]:
                embed_cat[j, v] = rng.normal(0, 0.01, k).astype(np.float32)

    # Adam state
    params = [linear_ord, embed_ord, linear_cat, embed_cat, bias]
    shapes = [p.shape for p in params]
    m = [np.zeros(s, np.float32) for s in shapes]
    v = [np.zeros(s, np.float32) for s in shapes]
    t = 0

    def compute_scores(Xb):
        """Return scores (n_batch, C) and intermediate sums for gradients."""
        nb = Xb.shape[0]
        scores = np.zeros((nb, C), np.float32)
        sum_emb = np.zeros((nb, k), np.float32)
        sum_emb_sq = np.zeros(nb, np.float32)
        # linear contributions
        for j, typ in enumerate(types):
            xj = Xb[:, j]
            if typ == "ordinal":
                std_val = (xj - mu[j]) / sd[j]
                # linear
                scores += std_val[:, None] * linear_ord[j]
                # embedding
                emb_contrib = std_val[:, None] * embed_ord[j]  # (nb, k)
                sum_emb += emb_contrib
                sum_emb_sq += (emb_contrib ** 2).sum(axis=1)
            else:
                for v in seen_cats[j]:
                    mask = (xj == v)
                    if not mask.any():
                        continue
                    scores[mask] += linear_cat[j, v]
                    emb_contrib = embed_cat[j, v]
                    sum_emb[mask] += emb_contrib
                    sum_emb_sq[mask] += (emb_contrib ** 2).sum()
        # interaction term
        inter = 0.5 * ((sum_emb ** 2).sum(axis=1) - sum_emb_sq)
        scores += inter[:, None]
        scores += bias
        return scores, sum_emb

    def evaluate(Xb, yb):
        scores, _ = compute_scores(Xb)
        probs = softmax(scores)
        preds = probs.argmax(axis=1)
        return (preds == yb).mean()

    # Training loop
    epochs = min(max_epochs, math.ceil(SAMPLES / n_tr))
    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, batch):
            idx = order[s:s + batch]
            Xb, yb = X_tr[idx], y_tr[idx]
            nb = len(yb)
            scores, sum_emb = compute_scores(Xb)
            probs = softmax(scores)
            probs[np.arange(nb), yb] -= 1.0
            grads = probs / nb  # (nb, C)

            # Gradients for bias
            g_bias = grads.sum(axis=0)

            # Gradients for linear and embeddings
            g_linear_ord = np.zeros_like(linear_ord)
            g_embed_ord = np.zeros_like(embed_ord)
            g_linear_cat = np.zeros_like(linear_cat)
            g_embed_cat = np.zeros_like(embed_cat)

            for j, typ in enumerate(types):
                xj = Xb[:, j]
                if typ == "ordinal":
                    std_val = (xj - mu[j]) / sd[j]
                    # linear
                    g_linear_ord[j] = (std_val[:, None] * grads).sum(axis=0)
                    # embedding
                    g_emb = grads[:, :, None] * (sum_emb[:, None, :] - embed_ord[j]) * std_val[:, None, None]
                    g_embed_ord[j] = g_emb.sum(axis=0)
                else:
                    for v in seen_cats[j]:
                        mask = (xj == v)
                        if not mask.any():
                            continue
                        g_linear_cat[j, v] = grads[mask].sum(axis=0)
                        g_emb = grads[mask][:, :, None] * (sum_emb[mask][:, None, :] - embed_cat[j, v])
                        g_embed_cat[j, v] = g_emb.sum(axis=0)

            # L2 regularization
            g_linear_ord += l2 * linear_ord
            g_embed_ord += l2 * embed_ord
            g_linear_cat += l2 * linear_cat
            g_embed_cat += l2 * embed_cat

            # Adam update
            t += 1
            grads_list = [g_linear_ord, g_embed_ord, g_linear_cat, g_embed_cat, g_bias]
            for i, (p, gr) in enumerate(zip(params, grads_list)):
                m[i] *= 0.9
                m[i] += 0.1 * gr
                v[i] *= 0.999
                v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    val_acc = evaluate(X_va, y_va)
    return val_acc, (linear_ord, embed_ord, linear_cat, embed_cat, bias, mu, sd, seen_cats, types)


def expand_params(compact, d, k, C):
    """Expand compact parameters to full (d,256,C) and (d,256,k) arrays."""
    linear_ord, embed_ord, linear_cat, embed_cat, bias, mu, sd, seen_cats, types = compact
    linear_full = np.zeros((d, 256, C), np.float32)
    embed_full = np.zeros((d, 256, k), np.float32)
    for j, typ in enumerate(types):
        if typ == "ordinal":
            for v in range(256):
                std_val = (v - mu[j]) / sd[j]
                linear_full[j, v] = linear_ord[j] * std_val
                embed_full[j, v] = embed_ord[j] * std_val
        else:
            for v in seen_cats[j]:
                linear_full[j, v] = linear_cat[j, v]
                embed_full[j, v] = embed_cat[j, v]
    return linear_full, embed_full, bias


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    # Hyperparameter search on validation split (last 20%)
    best_acc = -1
    best_k = 4
    best_lr = LR
    best_compact = None
    for k in K_CANDIDATES:
        for lr in LR_CANDIDATES:
            val_acc, compact = train_fm(X, y, card, k, lr, L2, BATCH, MAX_EPOCHS, SEED)
            if val_acc > best_acc:
                best_acc = val_acc
                best_k = k
                best_lr = lr
                best_compact = compact
                print(f"Tuning: k={k}, lr={lr:.0e}, val_acc={val_acc:.4f}", file=sys.stderr)

    print(f"Best: k={best_k}, lr={best_lr:.0e}, val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best hyperparameters
    _, compact = train_fm(X, y, card, best_k, best_lr, L2, BATCH, MAX_EPOCHS, SEED, val_frac=0.0)
    linear_full, embed_full, bias = expand_params(compact, d, best_k, C)

    # Write weights.bin
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, best_k, C)
    out += bias.astype("<f4").tobytes()
    out += linear_full.astype("<f4").tobytes()
    out += embed_full.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16L + 4L * (C + (long)d * 256 * C + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed = linear + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * k);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int f = 0; f < k; f++) sum_emb[f] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin = linear + ((long)j * 256 + v) * C;
            const float *emb = embed + ((long)j * 256 + v) * k;
            for (int c = 0; c < C; c++) scores[c] += lin[c];
            for (int f = 0; f < k; f++) sum_emb[f] += emb[f];
        }

        // interaction term: 0.5 * (|sum_emb|^2 - sum_j |emb_j|^2)
        // we need sum of squares of each emb_j. We can accumulate during the loop.
        // To avoid extra pass, we recompute sum of squares:
        float sum_emb_sq = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *emb = embed + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) sum_emb_sq += emb[f] * emb[f];
        }
        float sum_emb_norm_sq = 0.0f;
        for (int f = 0; f < k; f++) sum_emb_norm_sq += sum_emb[f] * sum_emb[f];
        float inter = 0.5f * (sum_emb_norm_sq - sum_emb_sq);
        for (int c = 0; c < C; c++) scores[c] += inter;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```