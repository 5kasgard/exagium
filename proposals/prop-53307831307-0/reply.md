```hypothesis
Family: label-nam (Neural Additive Model). Each of the 14 features gets a private embedding (256×4) and a 2-layer MLP (4→8→2), summed with a global bias for final logits. Additive structure captures nonlinear per-feature effects like GAM (0.8641) but with learned representations; low-rank per-feature MLPs keep inference fast (~700 mul-adds/item). Beats label-gbdt (0.8664) by matching FM's expressivity (0.8680) at linear-like speed. Fails if 4-dim embeddings are too small for categorical features or if feature interactions are essential (oracle gap 0.08 suggests they are).
```
```python
"""label-nam: Neural Additive Model for tabular classification.
Each feature processed by embedding + 2-layer MLP, summed for final logits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy."""
import json, math, struct, sys
import numpy as np

E = 4
H = 8
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    
    embs = []
    W1s = []
    b1s = []
    W2s = []
    b2s = []
    
    for j in range(d):
        emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
        if types[j] == "categorical":
            emb[255] = 0.0
        W1 = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        embs.append(emb)
        W1s.append(W1)
        b1s.append(b1)
        W2s.append(W2)
        b2s.append(b2)
    
    prior = np.bincount(y, minlength=C).astype(np.float32)
    prior = prior / prior.sum()
    global_bias = np.log(prior + 1e-8).astype(np.float32)
    
    params = embs + W1s + b1s + W2s + b2s + [global_bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(idx)
            
            scores = np.tile(global_bias, (bs, 1))
            hiddens = []
            emb_indices = []
            
            for j in range(d):
                xj = xb[:, j]
                emb_indices.append(xj)
                emb_j = embs[j][xj]
                h = emb_j @ W1s[j] + b1s[j]
                h_relu = np.maximum(h, 0)
                hiddens.append((h, h_relu))
                out = h_relu @ W2s[j] + b2s[j]
                scores += out
            
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_scores = probs / bs
            
            grads = [np.zeros_like(p) for p in params]
            
            grads[d * 5] = grad_scores.sum(axis=0)
            
            for j in range(d):
                base = j * 5
                xj = emb_indices[j]
                h, h_relu = hiddens[j]
                
                grad_W2 = h_relu.T @ grad_scores
                grad_b2 = grad_scores.sum(axis=0)
                grads[base + 3] += grad_W2
                grads[base + 4] += grad_b2
                
                grad_h_relu = grad_scores @ W2s[j].T
                grad_h = grad_h_relu * (h > 0)
                
                emb_j = embs[j][xj]
                grad_W1 = emb_j.T @ grad_h
                grad_b1 = grad_h.sum(axis=0)
                grads[base + 1] += grad_W1
                grads[base + 2] += grad_b1
                
                grad_emb = grad_h @ W1s[j].T
                grad_emb_full = np.zeros_like(embs[j])
                np.add.at(grad_emb_full, xj, grad_emb)
                grads[base + 0] += grad_emb_full
            
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                if p.ndim == 2:
                    gr = gr + L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    magic = 0x4E414D31
    header = struct.pack("<5i", magic, d, E, H, C)
    
    arrays = []
    for j in range(d):
        arrays.append(embs[j].ravel())
        arrays.append(W1s[j].ravel())
        arrays.append(b1s[j].ravel())
        arrays.append(W2s[j].ravel())
        arrays.append(b2s[j].ravel())
    arrays.append(global_bias.ravel())
    
    all_floats = np.concatenate(arrays).astype(np.float32)
    out = header + all_floats.tobytes()
    
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-nam: Neural Additive Model inference.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class index (argmax of C scores). */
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
    if (nw < 20 || hd[0] != 0x4E414D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    
    long expected = 20L + (long)d * (256L*E + (long)E*H + H + (long)H*C + C) * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    
    const float *p = (const float *)(hd + 5);
    
    const float **emb = malloc(d * sizeof(float*));
    const float **W1 = malloc(d * sizeof(float*));
    const float **b1 = malloc(d * sizeof(float*));
    const float **W2 = malloc(d * sizeof(float*));
    const float **b2 = malloc(d * sizeof(float*));
    
    for (int j = 0; j < d; j++) {
        emb[j] = p; p += 256 * E;
        W1[j] = p; p += E * H;
        b1[j] = p; p += H;
        W2[j] = p; p += H * C;
        b2[j] = p; p += C;
    }
    const float *global_bias = p;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    
    float *scores = malloc(C * sizeof(float));
    float *h = malloc(H * sizeof(float));
    float *h_relu = malloc(H * sizeof(float));
    float *emb_vec = malloc(E * sizeof(float));
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        for (int c = 0; c < C; c++) scores[c] = global_bias[c];
        
        for (int j = 0; j < d; j++) {
            uint8_t idx = xi[j];
            
            const float *e = emb[j] + (size_t)idx * E;
            for (int e_idx = 0; e_idx < E; e_idx++) emb_vec[e_idx] = e[e_idx];
            
            for (int u = 0; u < H; u++) {
                float sum = b1[j][u];
                for (int e_idx = 0; e_idx < E; e_idx++) {
                    sum += emb_vec[e_idx] * W1[j][(size_t)e_idx * H + u];
                }
                h[u] = sum;
                h_relu[u] = sum > 0.0f ? sum : 0.0f;
            }
            
            for (int c = 0; c < C; c++) {
                float sum = b2[j][c];
                for (int u = 0; u < H; u++) {
                    sum += h_relu[u] * W2[j][(size_t)u * C + c];
                }
                scores[c] += sum;
            }
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    
    return 0;
}
```