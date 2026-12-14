```hypothesis
Family: label-embmlp (embedding + small MLP). Ordinal columns are z-scored; categorical columns get learned embeddings (dim=4) instead of one-hot, reducing input dimension from 100+ to ~38. A single ReLU layer (H=16) then classifies. This should match label-linear accuracy with lower inference cost (fewer multiply-adds) and beat it by capturing categorical interactions. Failure: if dev accuracy ≤0.8524 or Ir/item ≥719.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
EMBED_DIM = 4
HIDDEN_CANDIDATES = [8, 16, 32]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def preprocess(card, X_bytes):
    """Return (Z_float32, cat_info) where Z = [ordinal_norm | cat_indices] and cat_info per column."""
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    ordinal_cols = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_cols = [j for j, t in enumerate(types) if t == "categorical"]
    # ordinal normalization
    ord_mean = np.zeros(len(ordinal_cols), np.float32)
    ord_std = np.ones(len(ordinal_cols), np.float32)
    for idx, j in enumerate(ordinal_cols):
        v = X_bytes[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std()
        ord_mean[idx] = mu
        ord_std[idx] = sd if sd > 0 else 1.0
    # categorical: map each byte to 0..num_cat (last = unseen=255)
    cat_num = []
    cat_maps = []  # 256 uint8 per column
    for j in cat_cols:
        vals = np.unique(X_bytes[:, j])
        # training categories are those != 255
        train_vals = vals[vals != 255]
        num_cat = len(train_vals)
        cat_num.append(num_cat)
        mp = np.full(256, num_cat, dtype=np.uint8)  # default to unseen index
        mp[train_vals] = np.arange(num_cat, dtype=np.uint8)
        cat_maps.append(mp)
    # build Z: ordinal normalized + categorical indices (will be embedded later)
    n = X_bytes.shape[0]
    Z_ord = np.zeros((n, len(ordinal_cols)), np.float32)
    for idx, j in enumerate(ordinal_cols):
        Z_ord[:, idx] = (X_bytes[:, j].astype(np.float32) - ord_mean[idx]) / ord_std[idx]
    Z_cat_idx = np.zeros((n, len(cat_cols)), np.uint8)
    for idx, j in enumerate(cat_cols):
        Z_cat_idx[:, idx] = cat_maps[idx][X_bytes[:, j]]
    return Z_ord, Z_cat_idx, (ord_mean, ord_std, cat_num, cat_maps)

def train_mlp(Z_ord, Z_cat_idx, y, cat_num, embed_dim, H, rng, n_iter):
    """Train MLP on given data, return weights dict."""
    n, d_ord = Z_ord.shape
    d_cat = Z_cat_idx.shape[1]
    # embeddings: list of (num_cat+1, embed_dim)
    emb = [rng.normal(0, 0.01, (cn + 1, embed_dim)).astype(np.float32) for cn in cat_num]
    # MLP: input_dim = d_ord + d_cat*embed_dim
    inp_dim = d_ord + d_cat * embed_dim
    W1 = (rng.uniform(-1, 1, (inp_dim, H)) * math.sqrt(6.0 / inp_dim)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, 2)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(2, np.float32)
    params = emb + [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(n_iter):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z_ord, z_cat, yy = Z_ord[idx], Z_cat_idx[idx], y[idx]
            # forward
            emb_out = np.concatenate([e[z_cat[:, i]] for i, e in enumerate(emb)], axis=1)
            x = np.concatenate([z_ord, emb_out], axis=1)
            a1 = x @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2
            # softmax + grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backprop
            gW2 = h.T @ g + L2 * W2
            gb2 = g.sum(0)
            gh = g @ W2.T
            gh *= (a1 > 0)
            gW1 = x.T @ gh + L2 * W1
            gb1 = gh.sum(0)
            # embedding grads
            gemb = []
            for i in range(d_cat):
                gi = np.zeros_like(emb[i])
                np.add.at(gi, z_cat[:, i], gh[:, i*embed_dim:(i+1)*embed_dim])
                gi += L2 * emb[i]
                gemb.append(gi)
            grads = gemb + [gW1, gb1, gW2, gb2]
            t += 1
            for p, gr, (m, v) in zip(params, grads, state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return emb, W1, b1, W2, b2

def eval_acc(Z_ord, Z_cat_idx, y, cat_num, embed_dim, H, weights):
    emb, W1, b1, W2, b2 = weights
    n = Z_ord.shape[0]
    d_cat = Z_cat_idx.shape[1]
    emb_out = np.concatenate([e[Z_cat_idx[:, i]] for i, e in enumerate(emb)], axis=1)
    x = np.concatenate([Z_ord, emb_out], axis=1)
    h = np.maximum(x @ W1 + b1, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # split: last 20% for tuning
    split = n - n // 5
    X_tr, X_tune = X_bytes[:split], X_bytes[split:]
    y_tr, y_tune = y[:split], y[split:]
    # preprocess on training data only
    Z_ord_tr, Z_cat_tr, prep = preprocess(card, X_tr)
    Z_ord_tune, Z_cat_tune, _ = preprocess(card, X_tune)
    # reuse cat_maps from training for tune
    ord_mean, ord_std, cat_num, cat_maps = prep
    # apply training maps to tune
    types = card["input"]["types"]
    cat_cols = [j for j, t in enumerate(types) if t == "categorical"]
    for idx, j in enumerate(cat_cols):
        Z_cat_tune[:, idx] = cat_maps[idx][X_tune[:, j]]
    # grid search
    rng = np.random.default_rng(SEED)
    best_acc, best_H = -1, 16
    for H in HIDDEN_CANDIDATES:
        rng_i = np.random.default_rng(SEED + H)
        weights = train_mlp(Z_ord_tr, Z_cat_tr, y_tr, cat_num, EMBED_DIM, H, rng_i,
                            min(MAX_EPOCHS, math.ceil(SAMPLES / split)))
        acc = eval_acc(Z_ord_tune, Z_cat_tune, y_tune, cat_num, EMBED_DIM, H, weights)
        if acc > best_acc:
            best_acc, best_H = acc, H
    # retrain on full data
    Z_ord_full, Z_cat_full, prep_full = preprocess(card, X_bytes)
    ord_mean, ord_std, cat_num, cat_maps = prep_full
    rng_full = np.random.default_rng(SEED)
    weights = train_mlp(Z_ord_full, Z_cat_full, y, cat_num, EMBED_DIM, best_H, rng_full,
                        min(MAX_EPOCHS, math.ceil(SAMPLES / n)))
    emb, W1, b1, W2, b2 = weights
    # pack weights
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    ordinal_cols = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_cols = [j for j, t in enumerate(types) if t == "categorical"]
    # magic: 0x454D4244 ('EMBD' little-endian)
    out = struct.pack("<5i", 0x454D4244, d, best_H, 2, EMBED_DIM)
    # per column: type (0 ord, 1 cat), then params
    for j in range(d):
        if types[j] == "ordinal":
            idx = ordinal_cols.index(j)
            out += struct.pack("<bff", 0, ord_mean[idx], ord_std[idx])
        else:
            idx = cat_cols.index(j)
            out += struct.pack("<bi", 1, cat_num[idx])
    # embeddings
    for e in emb:
        out += e.astype("<f4").tobytes()
    # MLP
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], E = hd[4];
    if (C != 2 || E <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    unsigned char *p = wb + 20;
    // per column info
    float *ord_mean = malloc(d * sizeof(float));
    float *ord_std = malloc(d * sizeof(float));
    int *cat_num = malloc(d * sizeof(int));
    int *is_cat = malloc(d * sizeof(int));
    int cat_cols = 0;
    for (int j = 0; j < d; j++) {
        signed char type = *(signed char *)p; p++;
        if (type == 0) {
            is_cat[j] = 0;
            ord_mean[j] = *(float *)p; p += 4;
            ord_std[j] = *(float *)p; p += 4;
        } else {
            is_cat[j] = 1;
            cat_num[j] = *(int32_t *)p; p += 4;
            cat_cols++;
        }
    }
    // embeddings
    float **emb = malloc(cat_cols * sizeof(float *));
    int cat_idx = 0;
    for (int j = 0; j < d; j++) if (is_cat[j]) {
        int nc = cat_num[j];
        emb[cat_idx] = (float *)p;
        p += (nc + 1) * E * sizeof(float);
        cat_idx++;
    }
    // MLP weights
    int inp_dim = d - cat_cols + cat_cols * E;
    float *W1 = (float *)p; p += inp_dim * H * sizeof(float);
    float *b1 = (float *)p; p += H * sizeof(float);
    float *W2 = (float *)p; p += H * C * sizeof(float);
    float *b2 = (float *)p; p += C * sizeof(float);
    // validate total size
    if (p - wb != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_vec = malloc(inp_dim * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // build input vector
        int idx_in = 0, idx_cat = 0;
        for (int j = 0; j < d; j++) {
            if (!is_cat[j]) {
                in_vec[idx_in++] = (xi[j] - ord_mean[j]) / ord_std[j];
            } else {
                int nc = cat_num[j];
                unsigned char v = xi[j];
                int eidx = (v == 255 || v >= nc) ? nc : v;
                float *e = emb[idx_cat] + eidx * E;
                for (int e = 0; e < E; e++) in_vec[idx_in++] = e[e];
                idx_cat++;
            }
        }
        // hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int ii = 0; ii < inp_dim; ii++) sum += in_vec[ii] * W1[ii * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        // output
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```