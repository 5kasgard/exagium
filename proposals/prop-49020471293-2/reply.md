```hypothesis
Wide & Deep hybrid: linear per-byte lookups on all 14 features + tiny ReLU MLP (H=8) on the 5 ordinal features only.
Ordinal features (age, fnlwgt, education-num, capital-gain, capital-loss) have strong pairwise interactions
(e.g., age × capital-gain, education × hours) that a pure linear model misses. The deep branch adds ~56 FMA/item
(5×8 embed + 8×2 proj) atop the linear ~112 FMA, staying well below label-mlp16 cost. Grid-searches LR/L2 on the
tuning split (last 20% of train.in). Failure mode: if ordinal interactions are already linear or grid search picks
poor hyperparams, accuracy matches label-linear at slightly higher cost.
```
```python
"""Wide & Deep for tabular label tasks: linear per-byte lookups + tiny MLP on ordinal features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Grid search on last 20% for LR, L2; H=8 fixed.
Exports: magic 0x57494445, d, H, C, n_ord, ord_idx[n_ord]; float32 T_lin[d][256][C], b_lin[C],
T_deep[n_ord][256][H], b_deep1[H], W_deep2[H][C], b_deep2[C]."""
import json, math, struct, sys
import numpy as np

H = 8
LR_CHOICES = [1e-3, 3e-3]
L2_CHOICES = [1e-4, 1e-3]
BATCH, SAMPLES, MAX_EPOCHS, SEED = 64, 600000, 100, 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encoders(X, types):
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc

def encode(X, enc):
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

def train_split(X, y, enc, ordinal_idx, H, LR, L2, epochs, batch, rng):
    n, d = X.shape
    C = 2
    k = sum(E.shape[1] for E in enc)
    n_ord = len(ordinal_idx)
    X_ord = X[:, ordinal_idx]
    
    W_lin = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    W_emb = (rng.uniform(-1, 1, (n_ord, 256, H)) * math.sqrt(6.0 / (n_ord * 256))).astype(np.float32)
    b_emb = np.zeros(H, np.float32)
    W_deep = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_deep = np.zeros(C, np.float32)
    
    params = [W_lin, b_lin, W_emb, b_emb, W_deep, b_deep]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            z = encode(X[idx], enc)
            xo = X_ord[idx]
            yy = y[idx]
            
            logits_lin = z @ W_lin + b_lin
            emb_sum = np.zeros((len(idx), H), np.float32)
            for j in range(n_ord):
                emb_sum += W_emb[j, xo[:, j]]
            h = np.maximum(emb_sum + b_emb, 0)
            logits_deep = h @ W_deep + b_deep
            logits = logits_lin + logits_deep
            
            S = logits - logits.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            
            grad_W_lin = z.T @ g + L2 * W_lin
            grad_b_lin = g.sum(0)
            
            grad_h = g @ W_deep.T * (h > 0)
            grad_W_deep = h.T @ g + L2 * W_deep
            grad_b_deep = g.sum(0)
            
            grad_W_emb = np.zeros_like(W_emb)
            for i in range(len(idx)):
                for j in range(n_ord):
                    v = xo[i, j]
                    grad_W_emb[j, v] += grad_h[i]
            grad_b_emb = grad_h.sum(0)
            
            grads = [grad_W_lin, grad_b_lin, grad_W_emb, grad_b_emb, grad_W_deep, grad_b_deep]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    
    return params

def eval_model(X, y, enc, ordinal_idx, params):
    W_lin, b_lin, W_emb, b_emb, W_deep, b_deep = params
    n_ord = len(ordinal_idx)
    X_ord = X[:, ordinal_idx]
    z = encode(X, enc)
    logits_lin = z @ W_lin + b_lin
    emb_sum = np.zeros((len(X), W_emb.shape[2]), np.float32)
    for j in range(n_ord):
        emb_sum += W_emb[j, X_ord[:, j]]
    h = np.maximum(emb_sum + b_emb, 0)
    logits_deep = h @ W_deep + b_deep
    logits = logits_lin + logits_deep
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    ordinal_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    n_ord = len(ordinal_idx)
    
    n = len(X)
    split = int(n * 0.8)
    X_tr, X_tune = X[:split], X[split:]
    y_tr, y_tune = y[:split], y[split:]
    
    enc_tr = build_encoders(X_tr, types)
    
    best_acc = -1
    best_lr = LR_CHOICES[0]
    best_l2 = L2_CHOICES[0]
    
    for LR in LR_CHOICES:
        for L2 in L2_CHOICES:
            rng = np.random.default_rng(SEED)
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))
            params = train_split(X_tr, y_tr, enc_tr, ordinal_idx, H, LR, L2, epochs, BATCH, rng)
            acc = eval_model(X_tune, y_tune, enc_tr, ordinal_idx, params)
            if acc > best_acc:
                best_acc = acc
                best_lr, best_l2 = LR, L2
    
    enc_all = build_encoders(X, types)
    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_lin, b_lin, W_emb, b_emb, W_deep, b_deep = train_split(X, y, enc_all, ordinal_idx, H, best_lr, best_l2, epochs, BATCH, rng)
    
    T_lin = np.zeros((d, 256, C), np.float32)
    offset = 0
    for j in range(d):
        feat_dim = enc_all[j].shape[1]
        T_lin[j] = (enc_all[j] @ W_lin[offset:offset+feat_dim]).astype(np.float32)
        offset += feat_dim
    
    T_deep = W_emb
    
    out = struct.pack("<5i", 0x57494445, d, H, C, n_ord)
    out += struct.pack(f"<{n_ord}i", *ordinal_idx)
    out += T_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    out += T_deep.astype("<f4").tobytes()
    out += b_emb.astype("<f4").tobytes()
    out += W_deep.astype("<f4").tobytes()
    out += b_deep.astype("<f4").tobytes()
    
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Wide & Deep for tabular label tasks: ./infer weights.bin in.rec N
 * Linear per-byte lookups + tiny MLP on ordinal features. Output: argmax class byte. */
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
    if (nw < 20 || hd[0] != 0x57494445) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], n_ord = hd[4];
    if (C < 1 || C > 256 || n_ord < 0 || n_ord > d) { fprintf(stderr, "bad header\n"); return 3; }
    int32_t *ord_idx = hd + 5;
    const float *T_lin = (const float *)(ord_idx + n_ord);
    const float *b_lin = T_lin + (long)d * 256 * C;
    const float *T_deep = b_lin + C;
    const float *b_deep1 = T_deep + (long)n_ord * 256 * H;
    const float *W_deep2 = b_deep1 + H;
    const float *b_deep2 = W_deep2 + (long)H * C;
    long expected = 20 + 4L * n_ord + 4L * ((long)d * 256 * C + C + (long)n_ord * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lin_logits = malloc(sizeof(float) * C);
    float *emb_sum = malloc(sizeof(float) * H);
    float *h = malloc(sizeof(float) * H);
    float *deep_logits = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        for (int c = 0; c < C; c++) lin_logits[c] = b_lin[c];
        for (int j = 0; j < d; j++) {
            const float *t = T_lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) lin_logits[c] += t[c];
        }
        
        for (int u = 0; u < H; u++) emb_sum[u] = 0.0f;
        for (int o = 0; o < n_ord; o++) {
            int j = ord_idx[o];
            const float *t = T_deep + ((long)o * 256 + xi[j]) * H;
            for (int u = 0; u < H; u++) emb_sum[u] += t[u];
        }
        for (int u = 0; u < H; u++) {
            float v = emb_sum[u] + b_deep1[u];
            h[u] = v > 0.0f ? v : 0.0f;
        }
        for (int c = 0; c < C; c++) deep_logits[c] = b_deep2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            for (int c = 0; c < C; c++) deep_logits[c] += hu * W_deep2[(long)u * C + c];
        }
        
        unsigned char best = 0;
        float best_score = lin_logits[0] + deep_logits[0];
        for (int c = 1; c < C; c++) {
            float score = lin_logits[c] + deep_logits[c];
            if (score > best_score) {
                best_score = score;
                best = (unsigned char)c;
            }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```