```hypothesis
Family: label-emb (low-rank embeddings + linear). Categorical features get learned embeddings (size E), ordinal features are z-scored; concatenated vector fed to a linear layer. Beats label-linear by sharing strength across categories and capturing non-linear feature interactions via embeddings. If dev accuracy <= 0.8524 or cost per item > label-linear, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
E_CANDIDATES = [4, 8, 16, 32]  # embedding sizes to try on tuning split

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def split_data(X, y, val_frac=0.2):
    n = X.shape[0]
    val_size = int(n * val_frac)
    return (X[:-val_size], y[:-val_size], X[-val_size:], y[-val_size:])

def train_model(X, y, types, E, seed, epochs=None):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    C = 2
    # Compute ordinal stats on training data
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    num_ord = len(ord_idx)
    num_cat = len(cat_idx)
    D = num_ord + num_cat * E

    mu = np.zeros(d, np.float64)
    sigma = np.ones(d, np.float64)
    for j in ord_idx:
        v = X[:, j].astype(np.float64)
        mu[j], sigma[j] = v.mean(), v.std() or 1.0

    # Initialize parameters
    # Embeddings: for each categorical feature, 256 x E
    emb = [rng.normal(0, 0.01, (256, E)).astype(np.float32) for _ in cat_idx]
    W = rng.normal(0, 0.01, (D, C)).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = emb + [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb):
        # Xb: (batch, d) uint8
        batch = Xb.shape[0]
        h = np.zeros((batch, D), np.float32)
        col = 0
        for j in range(d):
            if types[j] == "ordinal":
                h[:, col] = (Xb[:, j].astype(np.float32) - mu[j]) / sigma[j]
                col += 1
            else:
                e = emb[cat_idx.index(j)]
                h[:, col:col+E] = e[Xb[:, j]]
                col += E
        logits = h @ W + b
        return logits, h

    def sg(logits, yb):
        # logits: (batch, C), yb: (batch,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return (probs / len(yb)).astype(np.float32)

    max_ep = epochs if epochs is not None else min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(max_ep):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, h = forward(xb)
            g = sg(logits, yb)  # (batch, C)

            # Gradients
            grad_W = h.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grad_h = g @ W.T  # (batch, D)

            grad_emb = [np.zeros_like(e) for e in emb]
            col = 0
            for j in range(d):
                if types[j] == "ordinal":
                    col += 1
                else:
                    ci = cat_idx.index(j)
                    e = emb[ci]
                    gh = grad_h[:, col:col+E]
                    np.add.at(grad_emb[ci], xb[:, j], gh)
                    col += E

            grads = grad_emb + [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    return mu, sigma, emb, W, b, D

def evaluate(X, y, types, mu, sigma, emb, W, b, D):
    n = X.shape[0]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    correct = 0
    for s in range(0, n, 1024):
        xb, yb = X[s:s+1024], y[s:s+1024]
        batch = xb.shape[0]
        h = np.zeros((batch, D), np.float32)
        col = 0
        for j in range(len(types)):
            if types[j] == "ordinal":
                h[:, col] = (xb[:, j].astype(np.float32) - mu[j]) / sigma[j]
                col += 1
            else:
                e = emb[cat_idx.index(j)]
                h[:, col:col+e.shape[1]] = e[xb[:, j]]
                col += e.shape[1]
        logits = h @ W + b
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    types = card["input"]["types"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Tuning split: last 20% in file order
    X_tr, y_tr, X_val, y_val = split_data(X, y, 0.2)

    best_E, best_acc = None, -1.0
    for E in E_CANDIDATES:
        mu, sigma, emb, W, b, D = train_model(X_tr, y_tr, types, E, seed=SEED + E, epochs=30)
        acc = evaluate(X_val, y_val, types, mu, sigma, emb, W, b, D)
        if acc > best_acc:
            best_acc, best_E = acc, E

    # Retrain on full data with best_E
    mu, sigma, emb, W, b, D = train_model(X, y, types, best_E, seed=SEED)

    # Save weights
    d = X.shape[1]
    C = 2
    num_ord = sum(1 for t in types if t == "ordinal")
    num_cat = sum(1 for t in types if t == "categorical")
    magic = 0x4C454D42  # "LEMB"
    header = struct.pack("<6I", magic, d, best_E, C, num_ord, num_cat)
    feat_info = bytearray()
    for t in types:
        feat_info.append(0 if t == "ordinal" else 1)
    ord_params = bytearray()
    for j, t in enumerate(types):
        if t == "ordinal":
            ord_params += struct.pack("<2f", mu[j], sigma[j])
    emb_params = bytearray()
    for e in emb:
        emb_params += e.astype("<f4").tobytes()
    linear_params = W.astype("<f4").tobytes() + b.astype("<f4").tobytes()

    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(feat_info)
        f.write(ord_params)
        f.write(emb_params)
        f.write(linear_params)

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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t*)wb;
    if (hd[0] != 0x4C454D42) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3], num_ord = hd[4], num_cat = hd[5];
    if (C != 2 || d != 14 || num_ord + num_cat != d) { fprintf(stderr, "bad header\n"); return 3; }

    unsigned char *feat_type = wb + 24;
    float *ord_params = (float*)(feat_type + d);
    int ord_param_count = num_ord * 2;
    float *emb_params = ord_params + ord_param_count;
    int emb_param_count = num_cat * 256 * E;
    float *linear_params = emb_params + emb_param_count;
    int D = num_ord + num_cat * E;
    int linear_param_count = D * C + C;
    long expected = 24 + d + 4*ord_param_count + 4*emb_param_count + 4*linear_param_count;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *W = linear_params;
    float *b = linear_params + D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(D * sizeof(float));
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int col = 0, cat_ptr = 0;
        for (int j = 0; j < d; j++) {
            if (feat_type[j] == 0) { // ordinal
                float mu = ord_params[2*cat_ptr];
                float sigma = ord_params[2*cat_ptr+1];
                h[col++] = (xi[j] - mu) / sigma;
            } else { // categorical
                float *e = emb_params + cat_ptr * 256 * E;
                float *row = e + xi[j] * E;
                for (int u = 0; u < E; u++) h[col++] = row[u];
                cat_ptr++;
            }
        }
        // linear layer
        scores[0] = b[0]; scores[1] = b[1];
        for (int c = 0; c < C; c++) {
            for (int j = 0; j < D; j++) scores[c] += h[j] * W[j*C + c];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```