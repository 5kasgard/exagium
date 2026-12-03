```hypothesis
Family: label-emb (embedding + MLP). Categorical features get learned dense embeddings (size E), ordinal features are z-scored. A single ReLU hidden layer (size H) captures non-linear interactions. This should beat label-linear by representing categorical similarities and feature crosses, while inference stays fast due to small E and H. If dev accuracy does not exceed label-linear (0.8524) by at least 0.005, the approach fails.
```

```python
"""label-emb: embedding + MLP for tabular classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes ordinal as z-scored, categorical as learned embeddings (size E).
Hidden layer size H (0 = linear). Adam lr 1e-3, L2 1e-4, batch 64, epochs 50.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all.
Weights format: magic 0x4C424D45, d, E, H, C, n_ord, n_cat; ordinal mean/std; cat embeddings [n_cat,256,E]; W1,b1[,W2,b2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
E_OPTS = [4, 8]
H_OPTS = [0, 16, 32]
LR_OPTS = [0.001, 0.003]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def split_data(X, y):
    n = X.shape[0]
    tune_size = n // 5
    return X[:-tune_size], y[:-tune_size], X[-tune_size:], y[-tune_size:]

def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)

def train_model(X_tr, y_tr, X_val, y_val, ordinal_idx, cat_idx, ordinal_mean, ordinal_std, E, H, lr, rng):
    n, d = X_tr.shape
    n_ord = len(ordinal_idx)
    n_cat = len(cat_idx)
    D = n_ord + n_cat * E
    C = 2

    # init parameters
    embed = [rng.normal(0, 0.01, (256, E)).astype(np.float32) for _ in range(n_cat)]
    if H:
        W1 = rng.normal(0, math.sqrt(2.0 / D), (D, H)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = rng.normal(0, math.sqrt(2.0 / D), (D, C)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    embed_state = [[(np.zeros_like(e), np.zeros_like(e)) for e in embed]]

    def forward(Xb):
        B = Xb.shape[0]
        F = np.empty((B, D), np.float32)
        # ordinal
        for i, idx in enumerate(ordinal_idx):
            F[:, i] = (Xb[:, idx].astype(np.float32) - ordinal_mean[i]) / ordinal_std[i]
        # categorical embeddings
        for j, idx in enumerate(cat_idx):
            F[:, n_ord + j*E : n_ord + (j+1)*E] = embed[j][Xb[:, idx]]
        if H:
            h = F @ params[0] + params[1]
            h = np.maximum(h, 0)
            out = h @ params[2] + params[3]
        else:
            out = F @ params[0] + params[1]
        return out, F

    def backward(F, h, out, yb):
        B = yb.shape[0]
        # softmax gradient
        p = np.exp(out - out.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        p[np.arange(B), yb] -= 1.0
        p /= B
        grads = []
        if H:
            # W2, b2
            gW2 = h.T @ p
            gb2 = p.sum(axis=0)
            grads.append(gW2 + L2 * params[2])
            grads.append(gb2)
            # h
            dh = p @ params[2].T
            dh[h <= 0] = 0
            # W1, b1
            gW1 = F.T @ dh
            gb1 = dh.sum(axis=0)
            grads.insert(0, gW1 + L2 * params[0])
            grads.insert(1, gb1)
            dF = dh @ params[0].T
        else:
            gW1 = F.T @ p
            gb1 = p.sum(axis=0)
            grads.append(gW1 + L2 * params[0])
            grads.append(gb1)
            dF = p @ params[0].T
        # embedding gradients
        embed_grads = [np.zeros_like(e) for e in embed]
        for j, idx in enumerate(cat_idx):
            indices = Xb[:, idx]
            np.add.at(embed_grads[j], indices, dF[:, n_ord + j*E : n_ord + (j+1)*E])
            embed_grads[j] += L2 * embed[j]
        return grads, embed_grads

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            out, F = forward(Xb)
            if H:
                h = np.maximum(F @ params[0] + params[1], 0)
            else:
                h = None
            param_grads, embed_grads = backward(F, h, out, yb)
            t += 1
            # update params
            for i, (p, gr) in enumerate(zip(params, param_grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            # update embeddings
            for j in range(n_cat):
                m, v = embed_state[0][j]
                gr = embed_grads[j]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                embed[j] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation
    val_logits, _ = forward(X_val)
    return accuracy(val_logits, y_val), (ordinal_mean, ordinal_std, embed, params)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    ordinal_idx = [i for i, t in enumerate(types) if t == "ordinal"]
    cat_idx = [i for i, t in enumerate(types) if t == "categorical"]
    n_ord, n_cat = len(ordinal_idx), len(cat_idx)

    # split
    X_tr, y_tr, X_val, y_val = split_data(X, y)

    # compute ordinal stats on training split
    ordinal_mean = X_tr[:, ordinal_idx].mean(axis=0).astype(np.float32)
    ordinal_std = X_tr[:, ordinal_idx].std(axis=0).astype(np.float32)
    ordinal_std[ordinal_std == 0] = 1.0

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_cfg = None
    best_params = None

    for E in E_OPTS:
        for H in H_OPTS:
            for lr in LR_OPTS:
                # use a fresh rng for each config? We'll just use the global rng (deterministic sequence)
                acc, params = train_model(X_tr, y_tr, X_val, y_val, ordinal_idx, cat_idx,
                                          ordinal_mean, ordinal_std, E, H, lr, rng)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (E, H, lr)
                    best_params = params

    print(f"Best config: E={best_cfg[0]}, H={best_cfg[1]}, lr={best_cfg[2]}, val_acc={best_acc:.4f}", file=sys.stderr)

    # retrain on full data with best config
    E, H, lr = best_cfg
    ordinal_mean_full = X[:, ordinal_idx].mean(axis=0).astype(np.float32)
    ordinal_std_full = X[:, ordinal_idx].std(axis=0).astype(np.float32)
    ordinal_std_full[ordinal_std_full == 0] = 1.0
    rng_final = np.random.default_rng(SEED)
    _, final_params = train_model(X, y, X[:1], y[:1], ordinal_idx, cat_idx,
                                  ordinal_mean_full, ordinal_std_full, E, H, lr, rng_final)
    ordinal_mean_f, ordinal_std_f, embed_f, params_f = final_params

    # write weights.bin
    d = X.shape[1]
    C = 2
    magic = 0x4C424D45  # 'EMBL'
    D = n_ord + n_cat * E
    # calculate expected size
    # header: 7 int32
    # ordinal: 2 * n_ord float32
    # embeddings: n_cat * 256 * E float32
    # params: if H: W1 (D*H), b1 (H), W2 (H*C), b2 (C) else: W1 (D*C), b1 (C)
    param_count = D * H + H + H * C + C if H else D * C + C
    total_floats = 2 * n_ord + n_cat * 256 * E + param_count
    total_bytes = 4 * 7 + 4 * total_floats

    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<7i", magic, d, E, H, C, n_ord, n_cat))
        f.write(ordinal_mean_f.astype("<f4").tobytes())
        f.write(ordinal_std_f.astype("<f4").tobytes())
        for e in embed_f:
            f.write(e.astype("<f4").tobytes())
        for p in params_f:
            f.write(p.astype("<f4").tobytes())
    # verify size
    import os
    assert os.path.getsize(sys.argv[4]) == total_bytes

if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N */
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
    if (nw < 28 || hd[0] != 0x4C424D45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4], n_ord = hd[5], n_cat = hd[6];
    if (C != 2 || d != n_ord + n_cat) { fprintf(stderr, "bad dimensions\n"); return 3; }
    int D = n_ord + n_cat * E;
    long expected_floats = 2L * n_ord + (long)n_cat * 256 * E + (H ? (long)D * H + H + (long)H * C + C : (long)D * C + C);
    if (nw != 28 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 7);
    const float *ordinal_mean = ptr; ptr += n_ord;
    const float *ordinal_std  = ptr; ptr += n_ord;
    const float *embeddings = ptr; ptr += (long)n_cat * 256 * E;
    const float *W1 = ptr; ptr += (long)D * (H ? H : C);
    const float *b1 = ptr; ptr += (H ? H : C);
    const float *W2 = H ? ptr : NULL; if (H) ptr += (long)H * C;
    const float *b2 = H ? ptr : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * D);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // ordinal
        for (int j = 0; j < n_ord; j++) {
            feat[j] = (xi[j] - ordinal_mean[j]) / ordinal_std[j];
        }
        // categorical embeddings
        for (int j = 0; j < n_cat; j++) {
            const float *emb = embeddings + (long)j * 256 * E;
            int idx = xi[n_ord + j];
            for (int e = 0; e < E; e++) feat[n_ord + j * E + e] = emb[(long)idx * E + e];
        }

        if (H) {
            // hidden = ReLU(feat @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int f = 0; f < D; f++) sum += feat[f] * W1[(long)f * H + h];
                hidden[h] = sum > 0 ? sum : 0;
            }
            // logits = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = feat @ W1 + b1
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int f = 0; f < D; f++) sum += feat[f] * W1[(long)f * C + c];
                logits[c] = sum;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```