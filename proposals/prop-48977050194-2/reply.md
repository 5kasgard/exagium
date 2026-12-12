```hypothesis
Family: label-embmlp (embedding MLP). Categorical columns get learned embeddings (size 8) instead of one-hot, ordinal columns are z-scored scalars. A single ReLU hidden layer (32 units) follows. This reduces input dimension from ~2000 (one-hot) to 70, lowering inference cost while capturing categorical interactions. Hyperparameters (embedding size, hidden size, lr, L2) are chosen on the last 20% of train.in, then retrained on all data. If dev accuracy ≤ label-linear (0.8524) or inference cost ≥ label-linear, the hypothesis fails.
```

```python
"""label-embmlp: embedding MLP for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# hyperparameter grid (tuned on last 20% of train.in)
GRID = [
    {"E_cat": 4, "H": 16, "lr": 1e-3, "L2": 1e-4},
    {"E_cat": 4, "H": 32, "lr": 3e-3, "L2": 1e-4},
    {"E_cat": 8, "H": 16, "lr": 1e-3, "L2": 1e-5},
    {"E_cat": 8, "H": 32, "lr": 3e-3, "L2": 1e-4},
]
SEED_BASE, BATCH, SAMPLES, MAX_EPOCHS = 1, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_train_tune(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_n = int(n * tune_frac)
    return X[:-tune_n], y[:-tune_n], X[-tune_n:], y[-tune_n:]


def preprocess(card, X_train, X_tune):
    """Return (Z_train, Z_tune, ord_mean, ord_std, cat_offsets)."""
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    # ordinal: z-score on train
    ord_mean = X_train[:, ord_idx].mean(axis=0).astype(np.float32)
    ord_std = X_train[:, ord_idx].std(axis=0).astype(np.float32)
    ord_std[ord_std == 0] = 1.0
    Z_ord_train = (X_train[:, ord_idx].astype(np.float32) - ord_mean) / ord_std
    Z_ord_tune = (X_tune[:, ord_idx].astype(np.float32) - ord_mean) / ord_std
    # categorical: raw indices (0-255)
    Z_cat_train = X_train[:, cat_idx].astype(np.int32)
    Z_cat_tune = X_tune[:, cat_idx].astype(np.int32)
    return (Z_ord_train, Z_cat_train), (Z_ord_tune, Z_cat_tune), ord_mean, ord_std, (ord_idx, cat_idx)


def train_loop(cfg, Z_ord, Z_cat, y, C, rng):
    n, d_ord = Z_ord.shape
    n_cat = Z_cat.shape[1]
    E_cat, H = cfg["E_cat"], cfg["H"]
    input_dim = d_ord + n_cat * E_cat
    # init embeddings
    Emb = (rng.uniform(-1, 1, (n_cat, 256, E_cat)) * math.sqrt(6.0 / (256 + E_cat))).astype(np.float32)
    # init MLP
    W1 = (rng.uniform(-1, 1, (input_dim, H)) * math.sqrt(6.0 / input_dim)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [Emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z_ord, z_cat, yy = Z_ord[idx], Z_cat[idx], y[idx]
            # forward
            emb = Emb[np.arange(n_cat), z_cat.T].transpose(1, 0, 2).reshape(len(idx), -1)  # (B, n_cat*E_cat)
            x = np.concatenate([z_ord, emb], axis=1).astype(np.float32)
            a = x @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            gW2 = h.T @ g + cfg["L2"] * W2
            gb2 = g.sum(0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0
            gW1 = x.T @ gh + cfg["L2"] * W1
            gb1 = gh.sum(0)
            # embedding gradients
            gEmb = np.zeros_like(Emb)
            gx = gh @ W1.T
            g_emb_part = gx[:, d_ord:].reshape(len(idx), n_cat, E_cat)
            for j in range(n_cat):
                np.add.at(gEmb[j], z_cat[:, j], g_emb_part[:, j])
            gEmb += cfg["L2"] * Emb
            grads = [gEmb, gW1, gb1, gW2, gb2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= cfg["lr"] * m_hat / (np.sqrt(v_hat) + 1e-8)
    return Emb, W1, b1, W2, b2


def evaluate(Emb, W1, b1, W2, b2, Z_ord, Z_cat, y):
    n = Z_ord.shape[0]
    n_cat = Z_cat.shape[1]
    emb = Emb[np.arange(n_cat), Z_cat.T].transpose(1, 0, 2).reshape(n, -1)
    x = np.concatenate([Z_ord, emb], axis=1)
    h = np.maximum(x @ W1 + b1, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    # split train/tune (last 20%)
    X_train, y_train, X_tune, y_tune = split_train_tune(X, y)
    (Z_ord_tr, Z_cat_tr), (Z_ord_tu, Z_cat_tu), ord_mean, ord_std, (ord_idx, cat_idx) = preprocess(card, X_train, X_tune)
    best_cfg, best_acc = None, -1.0
    for i, cfg in enumerate(GRID):
        rng = np.random.default_rng(SEED_BASE + i)
        Emb, W1, b1, W2, b2 = train_loop(cfg, Z_ord_tr, Z_cat_tr, y_train, C, rng)
        acc = evaluate(Emb, W1, b1, W2, b2, Z_ord_tu, Z_cat_tu, y_tune)
        if acc > best_acc:
            best_acc, best_cfg = acc, cfg
    # retrain on all data with best config
    (Z_ord_all, Z_cat_all), _, ord_mean, ord_std, _ = preprocess(card, X, X[:1])  # dummy tune
    rng = np.random.default_rng(SEED_BASE + 99)
    Emb, W1, b1, W2, b2 = train_loop(best_cfg, Z_ord_all, Z_cat_all, y, C, rng)
    # pack weights
    d = card["input"]["bytes"]
    n_ord, n_cat = len(ord_idx), len(cat_idx)
    E_cat, H = best_cfg["E_cat"], best_cfg["H"]
    magic = 0x454D424D  # 'EMBM'
    header = struct.pack("<7i", magic, d, H, C, E_cat, n_ord, n_cat)
    # ordinal stats
    blob = header
    blob += ord_mean.astype("<f4").tobytes()
    blob += ord_std.astype("<f4").tobytes()
    # embeddings (n_cat, 256, E_cat)
    blob += Emb.astype("<f4").tobytes()
    # MLP
    blob += W1.astype("<f4").tobytes()
    blob += b1.astype("<f4").tobytes()
    blob += W2.astype("<f4").tobytes()
    blob += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (ordinal + categorical). Output: 1 byte class index. */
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
    if (nw < 28) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D424D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], E_cat = hd[4], n_ord = hd[5], n_cat = hd[6];
    if (d != n_ord + n_cat || C < 1 || C > 256 || H < 0 || E_cat < 1 || n_ord < 0 || n_cat < 0) {
        fprintf(stderr, "bad header values\n"); return 3;
    }
    int input_dim = n_ord + n_cat * E_cat;
    long expected = 28L
        + 4L * n_ord * 2                     // ord_mean, ord_std
        + 4L * (long)n_cat * 256 * E_cat     // embeddings
        + 4L * (long)input_dim * H           // W1
        + 4L * H                             // b1
        + 4L * (long)H * C                   // W2
        + 4L * C;                            // b2
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 28);
    const float *ord_mean = p; p += n_ord;
    const float *ord_std  = p; p += n_ord;
    const float *Emb      = p; p += (long)n_cat * 256 * E_cat;
    const float *W1       = p; p += (long)input_dim * H;
    const float *b1       = p; p += H;
    const float *W2       = p; p += (long)H * C;
    const float *b2       = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_vec = malloc(sizeof(float) * input_dim);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // build input vector
        int idx = 0;
        for (int j = 0; j < n_ord; j++) {
            in_vec[idx++] = (xi[j] - ord_mean[j]) / ord_std[j];
        }
        for (int j = 0; j < n_cat; j++) {
            const float *e = Emb + ((long)j * 256 + xi[n_ord + j]) * E_cat;
            for (int kk = 0; kk < E_cat; kk++) in_vec[idx++] = e[kk];
        }
        // hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int ii = 0; ii < input_dim; ii++) sum += in_vec[ii] * W1[(long)ii * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```