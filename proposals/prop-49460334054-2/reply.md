```hypothesis
label-emblin: Embedding-based linear model. Learns dense 4-d embeddings for each categorical feature value (8 features), concatenates with z-scored ordinal features (6), then logistic regression. Captures category similarities missed by one-hot encoding at linear-model inference speed (~400 Ir/item). Beats label-linear (0.8524) if embeddings encode semantic structure; fails if >0.855 not reached.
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
EMB_DIM = 4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    
    cat_indices = [j for j, t in enumerate(types) if t == "categorical"]
    ord_indices = [j for j, t in enumerate(types) if t == "ordinal"]
    num_cat = len(cat_indices)
    num_ord = len(ord_indices)
    
    cat_mappings = []
    cat_embeddings = []
    cat_sizes = []
    for j in cat_indices:
        vals = np.unique(X[:, j])
        mapping = {int(v): i for i, v in enumerate(vals)}
        cat_mappings.append(mapping)
        cat_sizes.append(len(vals))
        emb = (rng.uniform(-1, 1, (len(vals), EMB_DIM)) * math.sqrt(6.0 / len(vals))).astype(np.float32)
        cat_embeddings.append(emb)
    
    ord_means = []
    ord_stds = []
    for j in ord_indices:
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        ord_means.append(float(mu))
        ord_stds.append(float(sd))
    
    total_dim = num_cat * EMB_DIM + num_ord
    
    W = (rng.uniform(-1, 1, (total_dim, C)) * math.sqrt(6.0 / total_dim)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b] + cat_embeddings
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]
            yy = y[idx]
            
            batch_emb = np.zeros((len(idx), total_dim), dtype=np.float32)
            col = 0
            for ci, j in enumerate(cat_indices):
                mapping = cat_mappings[ci]
                emb = cat_embeddings[ci]
                for bi in range(len(idx)):
                    val = int(xi[bi, j])
                    if val in mapping:
                        batch_emb[bi, col:col+EMB_DIM] = emb[mapping[val]]
                col += EMB_DIM
            for oi, j in enumerate(ord_indices):
                v = xi[:, j].astype(np.float32)
                batch_emb[:, col] = (v - ord_means[oi]) / ord_stds[oi]
                col += 1
            
            logits = batch_emb @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)
            
            grad_W = batch_emb.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(0)
            
            grads = [grad_W, grad_b]
            grad_embeddings = [np.zeros_like(e) for e in cat_embeddings]
            for ci, j in enumerate(cat_indices):
                mapping = cat_mappings[ci]
                emb = cat_embeddings[ci]
                grad_emb = grad_embeddings[ci]
                for bi in range(len(idx)):
                    val = int(xi[bi, j])
                    if val in mapping:
                        idx_emb = mapping[val]
                        start = ci * EMB_DIM
                        grad_emb[idx_emb] += grad_logits[bi] @ W[start:start+EMB_DIM, :].T
                grads.append(grad_emb + L2 * emb)
            
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            
            for ci in range(num_cat):
                cat_embeddings[ci] = params[2 + ci]
    
    feature_info = np.zeros((d, 2), dtype=np.int32)
    cat_idx = 0
    ord_idx = 0
    for j in range(d):
        if types[j] == "categorical":
            feature_info[j] = [1, cat_idx]
            cat_idx += 1
        else:
            feature_info[j] = [0, ord_idx]
            ord_idx += 1
    
    out = struct.pack("<6i", 0x4C424D45, d, num_cat, num_ord, EMB_DIM, C)
    out += feature_info.astype("<i4").tobytes()
    for ci in range(num_cat):
        out += struct.pack("<i", cat_sizes[ci])
        out += cat_embeddings[ci].astype("<f4").tobytes()
    for oi in range(num_ord):
        out += struct.pack("<ff", ord_means[oi], ord_stds[oi])
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 24 || hd[0] != 0x4C424D45) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], num_cat = hd[2], num_ord = hd[3], EMB_DIM = hd[4], C = hd[5];
    if (C < 1 || C > 256 || d < 1 || num_cat < 0 || num_ord < 0 || EMB_DIM < 1) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    
    unsigned char *ptr = wb + 24;
    int32_t *feature_info = (int32_t *)ptr;
    ptr += d * 2 * sizeof(int32_t);
    
    float **cat_embeddings = malloc(num_cat * sizeof(float *));
    int *cat_sizes = malloc(num_cat * sizeof(int));
    for (int ci = 0; ci < num_cat; ci++) {
        if (ptr + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        int32_t sz = *(int32_t *)ptr; ptr += 4;
        cat_sizes[ci] = sz;
        if (ptr + (long)sz * EMB_DIM * 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        cat_embeddings[ci] = (float *)ptr;
        ptr += (long)sz * EMB_DIM * 4;
    }
    
    float *ord_means = malloc(num_ord * sizeof(float));
    float *ord_stds = malloc(num_ord * sizeof(float));
    for (int oi = 0; oi < num_ord; oi++) {
        if (ptr + 8 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        ord_means[oi] = *(float *)ptr; ptr += 4;
        ord_stds[oi] = *(float *)ptr; ptr += 4;
    }
    
    int total_dim = num_cat * EMB_DIM + num_ord;
    if (ptr + (long)total_dim * C * 4 + (long)C * 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
    float *W = (float *)ptr;
    ptr += (long)total_dim * C * 4;
    float *b = (float *)ptr;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(total_dim * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        int col = 0;
        for (int j = 0; j < d; j++) {
            int is_cat = feature_info[j * 2];
            int idx = feature_info[j * 2 + 1];
            if (is_cat) {
                int val = xi[j];
                if (val < cat_sizes[idx]) {
                    float *emb = cat_embeddings[idx] + (long)val * EMB_DIM;
                    for (int e = 0; e < EMB_DIM; e++) feat[col + e] = emb[e];
                } else {
                    for (int e = 0; e < EMB_DIM; e++) feat[col + e] = 0.0f;
                }
                col += EMB_DIM;
            } else {
                feat[col] = (xi[j] - ord_means[idx]) / ord_stds[idx];
                col++;
            }
        }
        
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < total_dim; f++) {
            float fv = feat[f];
            if (fv != 0.0f) {
                for (int c = 0; c < C; c++) scores[c] += fv * W[(long)f * C + c];
            }
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```