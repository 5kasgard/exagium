```hypothesis
We propose label-embedding-mlp: a one-hidden-layer MLP with learned embeddings for categorical columns and normalized scalars for ordinal columns. Embeddings capture category similarities better than one-hot, reducing dimensionality and improving generalization. On Adult, categorical columns dominate; embeddings should beat label-gbdt's 0.8664 or match label-mlp16's 0.8591 at lower cost (label-mlp16 uses 2325 Ir/item). Failure would be dev accuracy ≤0.8591 or instructions/item ≥2325.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR_OPTS = [1e-3, 3e-3]
EMB_DIM_OPTS = [4, 8, 16]
H_OPTS = [16, 32, 64]
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEARCH_EPOCHS = 30

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Adam:
    def __init__(self, params, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.t = 0
        self.m = [np.zeros_like(p, dtype=np.float32) for p in params]
        self.v = [np.zeros_like(p, dtype=np.float32) for p in params]
    def step(self, params, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g * g)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

def train_model(X, y, types, emb_dim, H, lr, epochs, rng):
    n, d = X.shape
    C = 2
    cat_cols = [j for j, t in enumerate(types) if t == "categorical"]
    ord_cols = [j for j, t in enumerate(types) if t == "ordinal"]
    n_cat = len(cat_cols)
    n_ord = len(ord_cols)
    input_dim = n_ord + n_cat * emb_dim

    # ordinal stats
    ord_mean = np.zeros(n_ord, np.float32)
    ord_std = np.ones(n_ord, np.float32)
    for idx, j in enumerate(ord_cols):
        v = X[:, j].astype(np.float32)
        ord_mean[idx] = v.mean()
        ord_std[idx] = v.std() or 1.0

    # embeddings
    embeddings = []
    for _ in range(n_cat):
        e = rng.normal(0, 1, (256, emb_dim)).astype(np.float32) * math.sqrt(2.0 / emb_dim)
        embeddings.append(e)

    # MLP weights
    W1 = rng.uniform(-1, 1, (input_dim, H)).astype(np.float32) * math.sqrt(6.0 / input_dim)
    b1 = np.zeros(H, np.float32)
    W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2] + embeddings
    opt = Adam(params, lr)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            # build Z_batch
            Z_parts = []
            off = 0
            for j in range(d):
                if j in ord_cols:
                    oidx = ord_cols.index(j)
                    vals = (xb[:, j].astype(np.float32) - ord_mean[oidx]) / ord_std[oidx]
                    Z_parts.append(vals[:, None])
                    off += 1
                else:
                    cidx = cat_cols.index(j)
                    Z_parts.append(embeddings[cidx][xb[:, j]])
                    off += emb_dim
            Z = np.concatenate(Z_parts, axis=1)  # (B, input_dim)

            # forward
            a1 = Z @ W1 + b1
            h = np.maximum(a1, 0, dtype=np.float32)
            logits = h @ W2 + b2

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # backprop
            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h[a1 <= 0] = 0
            grad_W1 = Z.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)

            # embedding gradients
            grad_Z = grad_h @ W1.T
            off = 0
            emb_grads = [np.zeros_like(e) for e in embeddings]
            for j in range(d):
                if j in ord_cols:
                    off += 1
                else:
                    cidx = cat_cols.index(j)
                    g = grad_Z[:, off:off+emb_dim]
                    np.add.at(emb_grads[cidx], xb[:, j], g)
                    off += emb_dim

            all_grads = [grad_W1, grad_b1, grad_W2, grad_b2] + emb_grads
            opt.step(params, all_grads)

    return ord_mean, ord_std, embeddings, W1, b1, W2, b2

def evaluate(X, y, types, ord_mean, ord_std, embeddings, W1, b1, W2, b2):
    n, d = X.shape
    cat_cols = [j for j, t in enumerate(types) if t == "categorical"]
    ord_cols = [j for j, t in enumerate(types) if t == "ordinal"]
    n_cat = len(cat_cols)
    emb_dim = embeddings[0].shape[1]
    n_ord = len(ord_cols)
    input_dim = n_ord + n_cat * emb_dim

    correct = 0
    for s in range(0, n, 1024):
        xb = X[s:s+1024]
        yb = y[s:s+1024]
        B = len(yb)
        Z_parts = []
        off = 0
        for j in range(d):
            if j in ord_cols:
                oidx = ord_cols.index(j)
                vals = (xb[:, j].astype(np.float32) - ord_mean[oidx]) / ord_std[oidx]
                Z_parts.append(vals[:, None])
            else:
                cidx = cat_cols.index(j)
                Z_parts.append(embeddings[cidx][xb[:, j]])
        Z = np.concatenate(Z_parts, axis=1)
        h = np.maximum(Z @ W1 + b1, 0, dtype=np.float32)
        logits = h @ W2 + b2
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    C = card["classes"]
    d = X.shape[1]

    # split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_cfg = None
    best_state = None

    for emb_dim in EMB_DIM_OPTS:
        for H in H_OPTS:
            for lr in LR_OPTS:
                rng_cfg = np.random.default_rng(SEED + emb_dim * 1000 + H * 100 + int(lr * 10000))
                ord_mean, ord_std, embeddings, W1, b1, W2, b2 = train_model(
                    X_train, y_train, types, emb_dim, H, lr, SEARCH_EPOCHS, rng_cfg
                )
                acc = evaluate(X_val, y_val, types, ord_mean, ord_std, embeddings, W1, b1, W2, b2)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (emb_dim, H, lr)
                    best_state = (ord_mean.copy(), ord_std.copy(), [e.copy() for e in embeddings],
                                  W1.copy(), b1.copy(), W2.copy(), b2.copy())
                print(f"  emb={emb_dim} H={H} lr={lr} val_acc={acc:.4f}", file=sys.stderr)

    print(f"Best config: emb_dim={best_cfg[0]} H={best_cfg[1]} lr={best_cfg[2]} val_acc={best_acc:.4f}", file=sys.stderr)

    # retrain on full data
    emb_dim, H, lr = best_cfg
    rng_full = np.random.default_rng(SEED)
    ord_mean, ord_std, embeddings, W1, b1, W2, b2 = train_model(
        X, y, types, emb_dim, H, lr,
        min(MAX_EPOCHS, math.ceil(SAMPLES / n)),
        rng_full
    )

    # Build T matrices for each column
    cat_cols = [j for j, t in enumerate(types) if t == "categorical"]
    ord_cols = [j for j, t in enumerate(types) if t == "ordinal"]
    n_cat = len(cat_cols)
    n_ord = len(ord_cols)
    W = H if H else C
    T_list = []
    off = 0
    for j in range(d):
        if j in ord_cols:
            oidx = ord_cols.index(j)
            E = ((np.arange(256) - ord_mean[oidx]) / ord_std[oidx]).astype(np.float32)[:, None]  # (256,1)
            k = 1
        else:
            cidx = cat_cols.index(j)
            E = embeddings[cidx]  # (256, emb_dim)
            k = emb_dim
        T_list.append(E @ W1[off:off+k])  # (256, W)
        off += k
    T = np.stack(T_list, axis=0).astype("<f4")  # (d, 256, W)

    # Write weights
    magic = 0x54454D42  # "TEMB"
    out = struct.pack("<4i", magic, d, H, C)
    out += T.tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x54454D42) { fprintf(stderr, "bad weights\n"); return 3; }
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