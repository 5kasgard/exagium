```hypothesis
Family: label-emb-mlp (embedding + one ReLU hidden layer). Categorical features get learned embeddings (size = hidden size), ordinal features are z-scored, then a single hidden ReLU layer followed by a linear output. This captures non-linear feature interactions better than linear models while staying lightweight. If dev accuracy does not exceed label-linear (0.8524), the task is essentially linear or the hidden size is poorly chosen.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters to tune on the last 20% of train.in (file order)
HIDDEN_SIZES = [8, 16, 32]
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode(X, types, ord_stats, cat_sizes):
    """Return (Z_ord, Z_cat_idx) where Z_ord is normalized ordinal matrix (n, O),
       Z_cat_idx is categorical indices (n, K) as uint8."""
    n, d = X.shape
    O = sum(1 for t in types if t == "ordinal")
    K = d - O
    Z_ord = np.zeros((n, O), np.float32)
    Z_cat = np.zeros((n, K), np.uint8)
    oi = ci = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            mu, sd = ord_stats[j]
            Z_ord[:, oi] = (X[:, j].astype(np.float32) - mu) / sd
            oi += 1
        else:
            Z_cat[:, ci] = X[:, j]
            ci += 1
    return Z_ord, Z_cat


def accuracy(y_true, logits):
    return np.mean(np.argmax(logits, axis=1) == y_true)


def train_model(Z_ord, Z_cat, y, types, H, C, rng, n_samples, lr=LR, l2=L2, batch=BATCH, max_epochs=MAX_EPOCHS):
    """Train on given data, return params dict."""
    O = Z_ord.shape[1]
    K = Z_cat.shape[1]
    in_dim = O + K * H
    # embeddings: list of K arrays (256, H)
    emb = [(rng.uniform(-1, 1, (256, H)) * math.sqrt(6.0 / H)).astype(np.float32) for _ in range(K)]
    W1 = (rng.uniform(-1, 1, (in_dim, H)) * math.sqrt(6.0 / in_dim)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    emb_state = [(np.zeros_like(e), np.zeros_like(e)) for e in emb]
    t = 0
    n = len(y)
    for _ in range(min(max_epochs, math.ceil(n_samples / n))):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z_ord, z_cat, yy = Z_ord[idx], Z_cat[idx], y[idx]
            bsz = len(idx)
            # forward
            # embedding lookup
            emb_vecs = np.concatenate([emb[k][z_cat[:, k]] for k in range(K)], axis=1)  # (bsz, K*H)
            x = np.concatenate([z_ord, emb_vecs], axis=1).astype(np.float32)  # (bsz, in_dim)
            a1 = x @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2
            # loss gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            g = probs / bsz  # (bsz, C)
            # backward
            grad_W2 = h.T @ g + l2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh *= (a1 > 0)
            grad_W1 = x.T @ gh + l2 * W1
            grad_b1 = gh.sum(0)
            # embedding gradients
            gx = gh @ W1.T  # (bsz, in_dim)
            g_emb = gx[:, O:].reshape(bsz, K, H)  # (bsz, K, H)
            # Adam updates
            t += 1
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            for k in range(K):
                gk = np.zeros((256, H), np.float32)
                idxs = z_cat[:, k]
                for j in range(H):
                    np.add.at(gk[:, j], idxs, g_emb[:, k, j])
                gk += l2 * emb[k]
                m, v = emb_state[k]
                m *= 0.9; m += 0.1 * gk
                v *= 0.999; v += 0.001 * gk * gk
                emb[k] -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return {"emb": emb, "W1": W1, "b1": b1, "W2": W2, "b2": b2}


def predict(params, Z_ord, Z_cat):
    emb, W1, b1, W2, b2 = params["emb"], params["W1"], params["b1"], params["W2"], params["b2"]
    K = len(emb)
    emb_vecs = np.concatenate([emb[k][Z_cat[:, k]] for k in range(K)], axis=1)
    x = np.concatenate([Z_ord, emb_vecs], axis=1)
    h = np.maximum(x @ W1 + b1, 0)
    return h @ W2 + b2


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    C = card["classes"]
    n = len(y)
    tune_n = n // 5  # last 20%
    train_X, tune_X = X[:-tune_n], X[-tune_n:]
    train_y, tune_y = y[:-tune_n], y[-tune_n:]

    # ordinal stats on full train (for final model) and on train split (for tuning)
    ord_stats_full = {}
    ord_stats_split = {}
    for j, t in enumerate(types):
        if t == "ordinal":
            v_full = X[:, j].astype(np.float64)
            v_split = train_X[:, j].astype(np.float64)
            ord_stats_full[j] = (float(v_full.mean()), float(v_full.std() or 1.0))
            ord_stats_split[j] = (float(v_split.mean()), float(v_split.std() or 1.0))

    # encode
    Z_ord_tr, Z_cat_tr = encode(train_X, types, ord_stats_split, None)
    Z_ord_tu, Z_cat_tu = encode(tune_X, types, ord_stats_split, None)

    best_H, best_acc = None, -1
    for H in HIDDEN_SIZES:
        rng = np.random.default_rng(SEED * 100 + H)
        params = train_model(Z_ord_tr, Z_cat_tr, train_y, types, H, C, rng, SAMPLES)
        logits = predict(params, Z_ord_tu, Z_cat_tu)
        acc = accuracy(tune_y, logits)
        if acc > best_acc:
            best_acc, best_H = acc, H

    # retrain on full data with best_H
    Z_ord_full, Z_cat_full = encode(X, types, ord_stats_full, None)
    rng = np.random.default_rng(SEED * 100 + best_H)
    params = train_model(Z_ord_full, Z_cat_full, y, types, best_H, C, rng, SAMPLES)

    # pack weights
    O = sum(1 for t in types if t == "ordinal")
    K = len(types) - O
    # types byte array
    type_bytes = bytearray(1 if t == "categorical" else 0 for t in types)
    # ordinal mean, std
    ord_mean = np.array([ord_stats_full[j][0] for j, t in enumerate(types) if t == "ordinal"], dtype=np.float32)
    ord_std = np.array([ord_stats_full[j][1] for j, t in enumerate(types) if t == "ordinal"], dtype=np.float32)
    # embeddings: K * 256 * H
    emb_flat = np.concatenate([e.ravel() for e in params["emb"]]).astype(np.float32)
    # W1, b1, W2, b2
    W1, b1, W2, b2 = params["W1"].astype(np.float32), params["b1"].astype(np.float32), params["W2"].astype(np.float32), params["b2"].astype(np.float32)

    # compute total size for validation
    magic = 0x454D424C  # "LMBE" little-endian
    hdr = struct.pack("<4i", magic, X.shape[1], best_H, C)
    # align after types
    type_arr = bytes(type_bytes)
    pad = (4 - (len(type_arr) % 4)) % 4
    out = hdr + type_arr + b"\x00" * pad
    out += ord_mean.tobytes() + ord_std.tobytes()
    out += emb_flat.tobytes()
    out += W1.tobytes() + b1.tobytes() + W2.tobytes() + b2.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>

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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D424C) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    unsigned char *p = (unsigned char *)(hd + 4);
    unsigned char *types = p; p += d;
    p = (unsigned char *)(((uintptr_t)p + 3) & ~3);  // align to 4
    int O = 0, K = 0;
    for (int i = 0; i < d; i++) { if (types[i]) K++; else O++; }
    float *ord_mean = (float *)p; p += O * sizeof(float);
    float *ord_std  = (float *)p; p += O * sizeof(float);
    float *emb = (float *)p; p += (long)K * 256 * H * sizeof(float);
    int in_dim = O + K * H;
    float *W1 = (float *)p; p += (long)in_dim * H * sizeof(float);
    float *b1 = (float *)p; p += H * sizeof(float);
    float *W2 = (float *)p; p += (long)H * C * sizeof(float);
    float *b2 = (float *)p; p += C * sizeof(float);
    if (p != wb + nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_vec = malloc(sizeof(float) * in_dim);
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int oi = 0, ci = 0;
        for (int j = 0; j < d; j++) {
            if (!types[j]) {
                in_vec[oi++] = (xi[j] - ord_mean[oi-1]) / ord_std[oi-1];
            } else {
                const float *e = emb + ((long)ci * 256 + xi[j]) * H;
                for (int h = 0; h < H; h++) in_vec[O + ci * H + h] = e[h];
                ci++;
            }
        }
        // hidden = ReLU(in_vec @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int w = 0; w < in_dim; w++) sum += in_vec[w] * W1[(long)w * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // scores = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```