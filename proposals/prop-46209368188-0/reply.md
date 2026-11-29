```hypothesis
We propose the label-emb family: a linear classifier on top of learned embeddings for categorical features (ordinal features are z-scored). This factorizes the per-category weights, reducing parameters and capturing category similarities, which should improve accuracy over label-linear on this tabular task with many categorical columns. If dev accuracy does not exceed 0.8524 (label-linear) or matches it at higher CPU cost, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
D_CANDIDATES = [2, 4, 8, 16]

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    types_list = card["input"]["types"]
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    val_size = n // 5
    train_size = n - val_size
    X_train, X_val = X_bytes[:train_size], X_bytes[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    ord_idx = [j for j, t in enumerate(types_list) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types_list) if t == "categorical"]
    n_ord = len(ord_idx)
    n_cat = len(cat_idx)

    def train_eval(D, X_tr, y_tr, X_va, y_va, final=False):
        means = np.zeros(d, np.float32)
        stds = np.ones(d, np.float32)
        for j in ord_idx:
            v = X_tr[:, j].astype(np.float32)
            means[j] = v.mean()
            stds[j] = v.std() or 1.0
        
        rng = np.random.default_rng(SEED)
        emb = {}
        for j in cat_idx:
            emb[j] = rng.normal(0, 0.01, (256, D)).astype(np.float32)
        feat_dim = n_ord + n_cat * D
        W = rng.normal(0, 0.01, (feat_dim, C)).astype(np.float32)
        b = np.zeros(C, np.float32)
        
        params = [emb[j] for j in cat_idx] + [W, b]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        
        n_tr = X_tr.shape[0]
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
        
        for epoch in range(epochs):
            order = rng.permutation(n_tr)
            for s in range(0, n_tr, BATCH):
                idx = order[s:s+BATCH]
                xb = X_tr[idx]
                yb = y_tr[idx]
                bs = len(yb)
                
                feats = np.zeros((bs, feat_dim), np.float32)
                for i, j in enumerate(ord_idx):
                    feats[:, i] = (xb[:, j].astype(np.float32) - means[j]) / stds[j]
                for i, j in enumerate(cat_idx):
                    feats[:, n_ord + i*D : n_ord + (i+1)*D] = emb[j][xb[:, j]]
                
                logits = feats @ W + b
                logits -= logits.max(axis=1, keepdims=True)
                exp_logits = np.exp(logits)
                probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                dlogits = probs
                dlogits[np.arange(bs), yb] -= 1.0
                dlogits /= bs
                
                dW = feats.T @ dlogits + L2 * W
                db = dlogits.sum(axis=0)
                dfeats = dlogits @ W.T
                
                emb_grads = {j: np.zeros_like(emb[j]) for j in cat_idx}
                for i, j in enumerate(cat_idx):
                    sl = dfeats[:, n_ord + i*D : n_ord + (i+1)*D]
                    np.add.at(emb_grads[j], xb[:, j], sl)
                
                grads = [emb_grads[j] for j in cat_idx] + [dW, db]
                
                t += 1
                for k, (p, g) in enumerate(zip(params, grads)):
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g * g
                    m_hat = m[k] / (1 - 0.9**t)
                    v_hat = v[k] / (1 - 0.999**t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        
        if final:
            return means, stds, emb, W, b
        else:
            bs = X_va.shape[0]
            feats = np.zeros((bs, feat_dim), np.float32)
            for i, j in enumerate(ord_idx):
                feats[:, i] = (X_va[:, j].astype(np.float32) - means[j]) / stds[j]
            for i, j in enumerate(cat_idx):
                feats[:, n_ord + i*D : n_ord + (i+1)*D] = emb[j][X_va[:, j]]
            logits = feats @ W + b
            preds = logits.argmax(axis=1)
            acc = (preds == y_va).mean()
            return acc
    
    best_D = D_CANDIDATES[0]
    best_acc = -1
    for D in D_CANDIDATES:
        acc = train_eval(D, X_train, y_train, X_val, y_val)
        if acc > best_acc:
            best_acc = acc
            best_D = D
    
    means, stds, emb, W, b = train_eval(best_D, X_bytes, y, None, None, final=True)
    
    magic = 0x454D424C
    types_arr = np.array([1 if t == "categorical" else 0 for t in types_list], dtype=np.uint8)
    types_padded = np.zeros(16, dtype=np.uint8)
    types_padded[:d] = types_arr
    
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<4I", magic, d, best_D, C))
        f.write(types_padded.tobytes())
        f.write(means.astype("<f4").tobytes())
        f.write(stds.astype("<f4").tobytes())
        for j in range(d):
            if types_list[j] == "categorical":
                f.write(emb[j].astype("<f4").tobytes())
        f.write(W.astype("<f4").tobytes())
        f.write(b.astype("<f4").tobytes())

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
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    if (nw < 32) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdu = (uint32_t *)wb;
    uint32_t magic = hdu[0];
    if (magic != 0x454D424C) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdu[1];
    int D = hdu[2];
    int C = hdu[3];
    if (d != 14) { fprintf(stderr, "unexpected d=%d\n", d); return 3; }
    if (C != 2) { fprintf(stderr, "unexpected C=%d\n", C); return 3; }

    unsigned char *types = wb + 16;
    int n_ord = 0, n_cat = 0;
    for (int i = 0; i < d; i++) {
        if (types[i]) n_cat++; else n_ord++;
    }
    int feat_dim = n_ord + n_cat * D;

    float *means = (float *)(wb + 32);
    float *stds = means + d;
    float *emb_base = (float *)(wb + 32 + 8 * d);

    float *emb_tables[14] = {0};
    float *emb_ptr = emb_base;
    for (int j = 0; j < d; j++) {
        if (types[j]) {
            emb_tables[j] = emb_ptr;
            emb_ptr += 256 * D;
        }
    }
    float *W = emb_ptr;
    float *b = W + feat_dim * C;

    long expected = 32 + 8 * d + n_cat * 256 * D * 4 + feat_dim * C * 4 + C * 4;
    if (nw != expected) {
        fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected);
        return 3;
    }

    float *feats = malloc(feat_dim * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int feat_idx = 0;
        for (int j = 0; j < d; j++) {
            if (types[j]) {
                const float *emb = emb_tables[j] + xi[j] * D;
                for (int u = 0; u < D; u++) feats[feat_idx++] = emb[u];
            } else {
                float val = (float)xi[j];
                feats[feat_idx++] = (val - means[j]) / stds[j];
            }
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < feat_dim; f++) sum += feats[f] * W[f * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        out_byte = best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```