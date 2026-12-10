```hypothesis
We propose a Factorization Machine (FM) with embeddings for categorical features and continuous ordinal features. FM captures pairwise feature interactions efficiently via low-rank embeddings, which is well-suited for tabular data with mixed categorical and ordinal features. The Adult dataset has 8 categorical features where interactions (e.g., education × occupation) are known to be predictive. FM adds minimal overhead over logistic regression: with embedding dimension k=8, inference cost is O(k·d) per item, similar to a small MLP. If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-mlp16 (2325 Ir/item), the model does not justify its complexity.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
K = 8
LR_CANDIDATES = [0.01, 0.003, 0.001]
L2 = 1e-4
BATCH = 64
EPOCHS = 20
VALID_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def preprocess(X, types):
    """Return ordinal stats and categorical mappings for each feature."""
    d = X.shape[1]
    ord_stats = []
    cat_maps = []
    cat_sizes = []
    for j in range(d):
        if types[j] == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std()
            if sd == 0:
                sd = 1.0
            ord_stats.append((mu, sd))
            cat_maps.append(None)
            cat_sizes.append(0)
        else:
            vals = np.unique(X[:, j])
            mapping = np.full(256, len(vals), dtype=np.uint8)
            mapping[vals] = np.arange(len(vals), dtype=np.uint8)
            cat_maps.append(mapping)
            cat_sizes.append(len(vals) + 1)  # +1 for unseen
            ord_stats.append(None)
    return ord_stats, cat_maps, cat_sizes

def init_params(ord_stats, cat_maps, cat_sizes, k, rng):
    d = len(ord_stats)
    bias = np.float32(0.0)
    ord_w = []
    ord_v = []
    cat_w = []
    cat_v = []
    for j in range(d):
        if ord_stats[j] is not None:
            ord_w.append(np.float32(0.0))
            ord_v.append(rng.normal(0, 0.01, k).astype(np.float32))
            cat_w.append(None)
            cat_v.append(None)
        else:
            sz = cat_sizes[j]
            cat_w.append(rng.normal(0, 0.01, sz).astype(np.float32))
            cat_v.append(rng.normal(0, 0.01, (sz, k)).astype(np.float32))
            ord_w.append(None)
            ord_v.append(None)
    return bias, ord_w, ord_v, cat_w, cat_v

def forward(X, bias, ord_w, ord_v, cat_w, cat_v, ord_stats, cat_maps, k):
    n = X.shape[0]
    logit = np.full(n, bias, dtype=np.float32)
    emb_sum = np.zeros((n, k), dtype=np.float32)
    emb_sq_sum = np.zeros(n, dtype=np.float32)
    for j in range(X.shape[1]):
        if ord_stats[j] is not None:
            mu, sd = ord_stats[j]
            x = (X[:, j].astype(np.float32) - mu) / sd
            w = ord_w[j]
            v = ord_v[j]
            logit += w * x
            emb_sum += v * x[:, None]
            emb_sq_sum += np.sum((v * x[:, None]) ** 2, axis=1)
        else:
            cat_idx = cat_maps[j][X[:, j]]
            w = cat_w[j][cat_idx]
            v = cat_v[j][cat_idx]
            logit += w
            emb_sum += v
            emb_sq_sum += np.sum(v ** 2, axis=1)
    fm = 0.5 * (np.sum(emb_sum ** 2, axis=1) - emb_sq_sum)
    logit += fm
    return logit

def loss_grad(logit, y):
    """Binary cross-entropy gradient w.r.t logit."""
    p = 1.0 / (1.0 + np.exp(-logit))
    grad = p - y.astype(np.float32)
    return grad

def backward(X, grad, ord_w, ord_v, cat_w, cat_v, ord_stats, cat_maps, k, l2):
    n = X.shape[0]
    dbias = np.sum(grad)
    d_ord_w = []
    d_ord_v = []
    d_cat_w = []
    d_cat_v = []
    emb_sum = np.zeros((n, k), dtype=np.float32)
    for j in range(X.shape[1]):
        if ord_stats[j] is not None:
            mu, sd = ord_stats[j]
            x = (X[:, j].astype(np.float32) - mu) / sd
            v = ord_v[j]
            emb_sum += v * x[:, None]
        else:
            cat_idx = cat_maps[j][X[:, j]]
            v = cat_v[j][cat_idx]
            emb_sum += v
    for j in range(X.shape[1]):
        if ord_stats[j] is not None:
            mu, sd = ord_stats[j]
            x = (X[:, j].astype(np.float32) - mu) / sd
            v = ord_v[j]
            w = ord_w[j]
            # gradient for linear weight
            gw = np.sum(grad * x) + l2 * w
            # gradient for embedding
            gv = (grad[:, None] * (emb_sum - v * x[:, None])).sum(axis=0) + l2 * v
            d_ord_w.append(gw)
            d_ord_v.append(gv)
            d_cat_w.append(None)
            d_cat_v.append(None)
        else:
            cat_idx = cat_maps[j][X[:, j]]
            v = cat_v[j][cat_idx]
            w = cat_w[j][cat_idx]
            gw = np.bincount(cat_idx, weights=grad, minlength=len(w)) + l2 * w
            gv = np.zeros_like(v, dtype=np.float32)
            for c in range(len(w)):
                mask = (cat_idx == c)
                if np.any(mask):
                    gv[c] = np.sum(grad[mask, None] * (emb_sum[mask] - v[c]), axis=0) + l2 * v[c]
            d_ord_w.append(None)
            d_ord_v.append(None)
            d_cat_w.append(gw.astype(np.float32))
            d_cat_v.append(gv.astype(np.float32))
    return dbias, d_ord_w, d_ord_v, d_cat_w, d_cat_v

def train_model(X, y, ord_stats, cat_maps, cat_sizes, k, lr, epochs, batch, l2, rng):
    bias, ord_w, ord_v, cat_w, cat_v = init_params(ord_stats, cat_maps, cat_sizes, k, rng)
    n = X.shape[0]
    m_ord_w = [np.zeros_like(w) if w is not None else None for w in ord_w]
    v_ord_w = [np.zeros_like(w) if w is not None else None for w in ord_w]
    m_ord_v = [np.zeros_like(v) if v is not None else None for v in ord_v]
    v_ord_v = [np.zeros_like(v) if v is not None else None for v in ord_v]
    m_cat_w = [np.zeros_like(w) if w is not None else None for w in cat_w]
    v_cat_w = [np.zeros_like(w) if w is not None else None for w in cat_w]
    m_cat_v = [np.zeros_like(v) if v is not None else None for v in cat_v]
    v_cat_v = [np.zeros_like(v) if v is not None else None for v in cat_v]
    mbias, vbias = 0.0, 0.0
    t = 0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb = X[idx]
            yb = y[idx]
            logit = forward(xb, bias, ord_w, ord_v, cat_w, cat_v, ord_stats, cat_maps, k)
            grad = loss_grad(logit, yb)
            dbias, d_ow, d_ov, d_cw, d_cv = backward(xb, grad, ord_w, ord_v, cat_w, cat_v, ord_stats, cat_maps, k, l2)
            t += 1
            # update bias
            mbias = beta1 * mbias + (1 - beta1) * dbias
            vbias = beta2 * vbias + (1 - beta2) * dbias * dbias
            mbias_hat = mbias / (1 - beta1 ** t)
            vbias_hat = vbias / (1 - beta2 ** t)
            bias -= lr * mbias_hat / (np.sqrt(vbias_hat) + eps)
            for j in range(len(ord_w)):
                if ord_w[j] is not None:
                    m = m_ord_w[j]; v = v_ord_w[j]
                    m[:] = beta1 * m + (1 - beta1) * d_ow[j]
                    v[:] = beta2 * v + (1 - beta2) * d_ow[j] ** 2
                    ord_w[j] -= lr * (m / (1 - beta1 ** t)) / (np.sqrt(v / (1 - beta2 ** t)) + eps)
                    m = m_ord_v[j]; v = v_ord_v[j]
                    m[:] = beta1 * m + (1 - beta1) * d_ov[j]
                    v[:] = beta2 * v + (1 - beta2) * d_ov[j] ** 2
                    ord_v[j] -= lr * (m / (1 - beta1 ** t)) / (np.sqrt(v / (1 - beta2 ** t)) + eps)
                else:
                    m = m_cat_w[j]; v = v_cat_w[j]
                    m[:] = beta1 * m + (1 - beta1) * d_cw[j]
                    v[:] = beta2 * v + (1 - beta2) * d_cw[j] ** 2
                    cat_w[j] -= lr * (m / (1 - beta1 ** t)) / (np.sqrt(v / (1 - beta2 ** t)) + eps)
                    m = m_cat_v[j]; v = v_cat_v[j]
                    m[:] = beta1 * m + (1 - beta1) * d_cv[j]
                    v[:] = beta2 * v + (1 - beta2) * d_cv[j] ** 2
                    cat_v[j] -= lr * (m / (1 - beta1 ** t)) / (np.sqrt(v / (1 - beta2 ** t)) + eps)
    return bias, ord_w, ord_v, cat_w, cat_v

def evaluate(X, y, bias, ord_w, ord_v, cat_w, cat_v, ord_stats, cat_maps, k):
    logit = forward(X, bias, ord_w, ord_v, cat_w, cat_v, ord_stats, cat_maps, k)
    pred = (logit > 0).astype(np.int64)
    return np.mean(pred == y)

def write_weights(path, card, bias, ord_w, ord_v, cat_w, cat_v, ord_stats, cat_maps, cat_sizes, k):
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    with open(path, "wb") as f:
        f.write(struct.pack("<I", 0x464D4C31))  # magic
        f.write(struct.pack("<3i", d, k, 2))    # d, k, C
        for j in range(d):
            if types[j] == "ordinal":
                f.write(struct.pack("<B", 0))  # type ordinal
                mu, sd = ord_stats[j]
                f.write(struct.pack("<2f", mu, sd))
                f.write(struct.pack("<f", ord_w[j]))
                f.write(ord_v[j].astype("<f4").tobytes())
            else:
                f.write(struct.pack("<B", 1))  # type categorical
                sz = cat_sizes[j]
                f.write(struct.pack("<I", sz))
                f.write(cat_maps[j].astype(np.uint8).tobytes())
                f.write(cat_w[j].astype("<f4").tobytes())
                f.write(cat_v[j].astype("<f4").tobytes())
        f.write(struct.pack("<f", bias))

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    n = X.shape[0]
    split = int(n * (1 - VALID_FRAC))
    X_train, y_train = X[:split], y[:split]
    X_valid, y_valid = X[split:], y[split:]
    # Preprocess on training split only
    ord_stats, cat_maps, cat_sizes = preprocess(X_train, types)
    rng = np.random.default_rng(SEED)
    best_lr = LR_CANDIDATES[0]
    best_acc = -1.0
    for lr in LR_CANDIDATES:
        rng_train = np.random.default_rng(SEED)
        bias, ord_w, ord_v, cat_w, cat_v = train_model(X_train, y_train, ord_stats, cat_maps, cat_sizes, K, lr, EPOCHS, BATCH, L2, rng_train)
        acc = evaluate(X_valid, y_valid, bias, ord_w, ord_v, cat_w, cat_v, ord_stats, cat_maps, K)
        if acc > best_acc:
            best_acc = acc
            best_lr = lr
    # Retrain on full data with best lr
    ord_stats_full, cat_maps_full, cat_sizes_full = preprocess(X, types)
    rng_full = np.random.default_rng(SEED)
    bias, ord_w, ord_v, cat_w, cat_v = train_model(X, y, ord_stats_full, cat_maps_full, cat_sizes_full, K, best_lr, EPOCHS, BATCH, L2, rng_full)
    write_weights(sys.argv[4], card, bias, ord_w, ord_v, cat_w, cat_v, ord_stats_full, cat_maps_full, cat_sizes_full, K)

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

typedef struct {
    uint8_t type;        // 0 ordinal, 1 categorical
    float mean, std;     // ordinal
    float w;             // ordinal linear weight
    float *v;            // ordinal embedding [k]
    uint32_t cat_sz;     // categorical
    uint8_t *map;        // categorical map[256]
    float *cat_w;        // categorical linear weights [cat_sz]
    float *cat_v;        // categorical embeddings [cat_sz * k]
} Feature;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    const unsigned char *p = wb;
    uint32_t magic = p[0] | p[1]<<8 | p[2]<<16 | p[3]<<24; p += 4;
    if (magic != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t d = *(int32_t*)p; p += 4;
    int32_t k = *(int32_t*)p; p += 4;
    int32_t C = *(int32_t*)p; p += 4;
    if (C != 2) { fprintf(stderr, "expected C=2\n"); return 3; }

    Feature *feat = calloc(d, sizeof(Feature));
    for (int j = 0; j < d; j++) {
        feat[j].type = *p++; p += 3; // align? we'll just read byte by byte
        if (feat[j].type == 0) { // ordinal
            feat[j].mean = *(float*)p; p += 4;
            feat[j].std  = *(float*)p; p += 4;
            feat[j].w    = *(float*)p; p += 4;
            feat[j].v = (float*)p; p += k * 4;
        } else { // categorical
            feat[j].cat_sz = *(uint32_t*)p; p += 4;
            feat[j].map = p; p += 256;
            feat[j].cat_w = (float*)p; p += feat[j].cat_sz * 4;
            feat[j].cat_v = (float*)p; p += feat[j].cat_sz * k * 4;
        }
    }
    float bias = *(float*)p; p += 4;
    if (p != wb + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    float *emb_sum = calloc(k, sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = bias;
        float emb_sq_sum = 0.0f;
        memset(emb_sum, 0, k * sizeof(float));
        for (int j = 0; j < d; j++) {
            uint8_t val = xi[j];
            if (feat[j].type == 0) {
                float xn = (val - feat[j].mean) / feat[j].std;
                logit += feat[j].w * xn;
                for (int f = 0; f < k; f++) {
                    float vxf = feat[j].v[f] * xn;
                    emb_sum[f] += vxf;
                    emb_sq_sum += vxf * vxf;
                }
            } else {
                uint8_t cat = feat[j].map[val];
                logit += feat[j].cat_w[cat];
                float *v = feat[j].cat_v + cat * k;
                for (int f = 0; f < k; f++) {
                    emb_sum[f] += v[f];
                    emb_sq_sum += v[f] * v[f];
                }
            }
        }
        float fm = 0.0f;
        for (int f = 0; f < k; f++) fm += emb_sum[f] * emb_sum[f];
        fm = 0.5f * (fm - emb_sq_sum);
        logit += fm;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```