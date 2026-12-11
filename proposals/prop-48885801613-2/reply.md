```hypothesis
We propose a linear model with learned entity embeddings for categorical features (size 4) and z-scored ordinal features. This reduces dimensionality vs one-hot encoding, captures category similarities, and should exceed label-linear accuracy (0.8524) at similar inference cost. If dev accuracy ≤ 0.8524, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split)
E = 4
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    
    ordinal_idx = [i for i, t in enumerate(types) if t == "ordinal"]
    cat_idx = [i for i, t in enumerate(types) if t == "categorical"]
    num_ordinal = len(ordinal_idx)
    num_categorical = len(cat_idx)
    
    # Normalize ordinal features
    X_ord = X[:, ordinal_idx].astype(np.float64)
    ord_mean = X_ord.mean(axis=0)
    ord_std = X_ord.std(axis=0)
    ord_std[ord_std == 0] = 1.0
    X_ord_norm = (X_ord - ord_mean) / ord_std
    
    X_cat = X[:, cat_idx]  # (n, num_categorical)
    
    rng = np.random.default_rng(SEED)
    embeddings = [rng.normal(0, 0.01, size=(256, E)).astype(np.float32) for _ in range(num_categorical)]
    
    D = num_ordinal + num_categorical * E
    W = rng.normal(0, 0.01, size=(D, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    
    params = embeddings + [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_ord = X_ord_norm[idx]
            x_cat = X_cat[idx]
            yy = y[idx]
            batch_size = len(idx)
            
            # Forward: concatenate ordinal and embeddings
            emb_concat = np.zeros((batch_size, num_categorical * E), dtype=np.float32)
            for c_i in range(num_categorical):
                emb_concat[:, c_i*E:(c_i+1)*E] = embeddings[c_i][x_cat[:, c_i]]
            x = np.concatenate([x_ord.astype(np.float32), emb_concat], axis=1)
            
            logits = x @ W + b
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(batch_size), yy] -= 1.0
            grad_logits /= batch_size
            
            grad_W = x.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0) + L2 * b
            
            grad_emb_concat = grad_logits @ W.T
            grad_emb_cat = grad_emb_concat[:, num_ordinal:]
            grad_embeddings = []
            for c_i in range(num_categorical):
                g = grad_emb_cat[:, c_i*E:(c_i+1)*E]
                grad_emb = np.zeros((256, E), dtype=np.float32)
                for i in range(batch_size):
                    grad_emb[x_cat[i, c_i]] += g[i]
                grad_emb += L2 * embeddings[c_i]
                grad_embeddings.append(grad_emb)
            
            grads = grad_embeddings + [grad_W, grad_b]
            t = epoch * (n // BATCH + 1) + (s // BATCH) + 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m = beta1 * m + (1 - beta1) * gr
                v = beta2 * v + (1 - beta2) * (gr * gr)
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
                state[i] = (m, v)
    
    # Write weights.bin
    magic = 0x454D424C
    header = struct.pack("<6I", magic, d, num_ordinal, num_categorical, E, C)
    types_bytes = bytearray([0 if t == "ordinal" else 1 for t in types])
    out = bytearray()
    out += header
    out += types_bytes
    for emb in embeddings:
        out += emb.astype("<f4").tobytes()
    for mu in ord_mean:
        out += struct.pack("<f", float(mu))
    for sd in ord_std:
        out += struct.pack("<f", float(sd))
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
    if (nw < 24) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x454D424C) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hd[1];
    int num_ordinal = hd[2];
    int num_categorical = hd[3];
    int E = hd[4];
    int C = hd[5];
    
    unsigned char *types = wb + 24;
    if (d < 0 || d > 256 || num_ordinal < 0 || num_categorical < 0 || E <= 0 || C <= 0 || C > 256) {
        fprintf(stderr, "bad weights: invalid dimensions\n"); return 3;
    }
    if (num_ordinal + num_categorical != d) {
        fprintf(stderr, "bad weights: ordinal+categorical != d\n"); return 3;
    }
    
    long expected = 24 + d;
    expected += (long)num_categorical * 256 * E * 4;
    expected += (long)num_ordinal * 2 * 4;
    int D = num_ordinal + num_categorical * E;
    expected += (long)D * C * 4;
    expected += (long)C * 4;
    
    if (nw != expected) {
        fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected);
        return 3;
    }
    
    unsigned char *ptr = wb + 24 + d;
    float **emb = malloc(num_categorical * sizeof(float*));
    for (int i = 0; i < num_categorical; i++) {
        emb[i] = (float *)ptr;
        ptr += 256 * E * 4;
    }
    float *ord_mean = (float *)ptr;
    ptr += num_ordinal * 4;
    float *ord_std = (float *)ptr;
    ptr += num_ordinal * 4;
    float *W = (float *)ptr;
    ptr += D * C * 4;
    float *b = (float *)ptr;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_concat = malloc(D * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        int ord_ptr = 0, cat_ptr = 0;
        for (int j = 0; j < d; j++) {
            if (types[j] == 0) {
                float val = (float)xi[j];
                x_concat[ord_ptr] = (val - ord_mean[ord_ptr]) / ord_std[ord_ptr];
                ord_ptr++;
            } else {
                int val = xi[j];
                const float *e = emb[cat_ptr] + val * E;
                for (int e_i = 0; e_i < E; e_i++)
                    x_concat[num_ordinal + cat_ptr * E + e_i] = e[e_i];
                cat_ptr++;
            }
        }
        
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < D; j++)
                sum += x_concat[j] * W[j * C + c];
            logits[c] = sum;
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    
    free(wb);
    if (x) free(x);
    free(emb);
    free(x_concat);
    free(logits);
    return 0;
}
```