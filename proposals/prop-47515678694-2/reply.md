```hypothesis
Family: label-embedding-mlp. Learns a small embedding per categorical feature (instead of one-hot) and a shared MLP on top of concatenated embeddings + normalized ordinal features. Should capture non-linear interactions better than label-linear while keeping inference fast (small dense matrix multiplies). Fails if dev accuracy ≤ 0.8524 or instructions/item ≥ label-linear (719).
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
GRID = [(2, 8), (4, 16), (8, 16)]  # (E, H)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def build_maps(X, types):
    """Return lists per feature: for ordinal (mean,std), for categorical (map256, K, emb)."""
    maps = []
    for j, t in enumerate(types):
        col = X[:, j]
        if t == "ordinal":
            mu, sd = col.mean(), col.std() or 1.0
            maps.append(("ord", mu.astype(np.float32), sd.astype(np.float32)))
        else:
            vals = np.unique(col)
            K = len(vals)
            mp = np.full(256, K, dtype=np.uint8)
            mp[vals] = np.arange(K, dtype=np.uint8)
            mp[255] = K  # unseen
            maps.append(("cat", mp, K))
    return maps

def make_Z(X, maps, embs, E):
    n, d = X.shape
    num_ord = sum(1 for m in maps if m[0]=="ord")
    num_cat = sum(1 for m in maps if m[0]=="cat")
    D = num_ord + num_cat * E
    Z = np.empty((n, D), np.float32)
    off = 0
    cat_idx = 0
    for j, m in enumerate(maps):
        if m[0] == "ord":
            Z[:, off] = (X[:, j].astype(np.float32) - m[1]) / m[2]
            off += 1
        else:
            mp, K = m[1], m[2]
            idx = mp[X[:, j]]
            Z[:, off:off+E] = embs[cat_idx][idx]
            off += E
            cat_idx += 1
    return Z

def train_once(Xtr, ytr, Xva, yva, maps, E, H, rng):
    n, d = Xtr.shape
    C = 2
    num_ord = sum(1 for m in maps if m[0]=="ord")
    num_cat = sum(1 for m in maps if m[0]=="cat")
    D = num_ord + num_cat * E
    # init embeddings
    embs = []
    for m in maps:
        if m[0] == "cat":
            K = m[2]
            emb = (rng.uniform(-1, 1, (K+1, E)) * math.sqrt(6.0/(K+1))).astype(np.float32)
            embs.append(emb)
    W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0/D)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0/H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2] + embs
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    Ztr = make_Z(Xtr, maps, embs, E)
    Zva = make_Z(Xva, maps, embs, E)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(Xtr)))
    for _ in range(epochs):
        order = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), BATCH):
            idx = order[s:s+BATCH]
            z, yy = Ztr[idx], ytr[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # loss grad
            P = np.exp(logits - logits.max(1, keepdims=True))
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            # backward
            dW2 = h.T @ g + L2 * W2
            db2 = g.sum(0)
            dh = g @ W2.T
            dh[a <= 0] = 0
            dW1 = z.T @ dh + L2 * W1
            db1 = dh.sum(0)
            dz = dh @ W1.T
            # embedding grads
            dembs = [np.zeros_like(e) for e in embs]
            off = num_ord
            cat_idx = 0
            for m in maps:
                if m[0] == "cat":
                    mp, K = m[1], m[2]
                    idx_batch = mp[Xtr[idx, cat_idx]]
                    np.add.at(dembs[cat_idx], idx_batch, dz[:, off:off+E])
                    off += E
                    cat_idx += 1
            grads = [dW1, db1, dW2, db2] + dembs
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    # eval
    a = Zva @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(1)
    acc = (pred == yva).mean()
    return acc, (W1, b1, W2, b2, embs)

def main():
    card = json.load(open(sys.argv[1]))
    types = card["input"]["types"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], np.int64)
    n = len(X)
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    tr_idx, va_idx = idx[:split], idx[split:]
    Xtr, ytr = X[tr_idx], y[tr_idx]
    Xva, yva = X[va_idx], y[va_idx]
    maps = build_maps(Xtr, types)
    best_acc, best_params, best_EH = -1, None, None
    for E, H in GRID:
        rng2 = np.random.default_rng(SEED + E*100 + H)
        acc, params = train_once(Xtr, ytr, Xva, yva, maps, E, H, rng2)
        if acc > best_acc:
            best_acc, best_params, best_EH = acc, params, (E, H)
    # retrain on all data
    maps_full = build_maps(X, types)
    rng3 = np.random.default_rng(SEED + best_EH[0]*100 + best_EH[1])
    _, final_params = train_once(X, y, X[:1], y[:1], maps_full, *best_EH, rng3)  # dummy val
    E, H = best_EH
    W1, b1, W2, b2, embs = final_params
    # write weights
    magic = 0x454D4244  # 'EMBD'
    d = card["input"]["bytes"]
    C = card["classes"]
    num_ord = sum(1 for m in maps_full if m[0]=="ord")
    num_cat = sum(1 for m in maps_full if m[0]=="cat")
    D = num_ord + num_cat * E
    out = struct.pack("<5i", magic, d, E, H, C)
    cat_idx = 0
    for m in maps_full:
        if m[0] == "ord":
            out += b'\x00' + struct.pack("<ff", m[1], m[2])
        else:
            mp, K = m[1], m[2]
            out += b'\x01' + mp.tobytes() + struct.pack("<H", K) + embs[cat_idx].astype("<f4").tobytes()
            cat_idx += 1
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t*)wb;
    if (hd[0] != 0x454D4244) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    unsigned char *p = wb + 20;
    int num_ord = 0, num_cat = 0;
    float *means = NULL, *stds = NULL;
    unsigned char **cat_map = NULL; uint16_t *cat_K = NULL; float **cat_emb = NULL;
    for (int j = 0; j < d; j++) {
        if (p >= wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        if (*p == 0) { // ordinal
            num_ord++;
            if (means == NULL) { means = malloc(d * sizeof(float)); stds = malloc(d * sizeof(float)); }
            if (p + 1 + 8 > wb + nw) { fprintf(stderr, "truncated ord\n"); return 3; }
            means[j] = *(float*)(p+1); stds[j] = *(float*)(p+9);
            p += 9;
        } else if (*p == 1) { // categorical
            num_cat++;
            if (cat_map == NULL) { cat_map = malloc(d * sizeof(unsigned char*)); cat_K = malloc(d * sizeof(uint16_t)); cat_emb = malloc(d * sizeof(float*)); }
            if (p + 1 + 256 + 2 > wb + nw) { fprintf(stderr, "truncated cat head\n"); return 3; }
            cat_map[j] = p + 1;
            cat_K[j] = *(uint16_t*)(p + 1 + 256);
            size_t emb_sz = (size_t)(cat_K[j] + 1) * E * sizeof(float);
            if (p + 1 + 256 + 2 + emb_sz > wb + nw) { fprintf(stderr, "truncated cat emb\n"); return 3; }
            cat_emb[j] = (float*)(p + 1 + 256 + 2);
            p += 1 + 256 + 2 + emb_sz;
        } else { fprintf(stderr, "bad feature type\n"); return 3; }
    }
    int D = num_ord + num_cat * E;
    if (p + (size_t)D * H * 4 + H * 4 + (size_t)H * C * 4 + C * 4 > wb + nw) { fprintf(stderr, "truncated mlp\n"); return 3; }
    float *W1 = (float*)p; p += D * H * 4;
    float *b1 = (float*)p; p += H * 4;
    float *W2 = (float*)p; p += H * C * 4;
    float *b2 = (float*)p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *Z = malloc(D * sizeof(float));
    float *h = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int off = 0;
        for (int j = 0; j < d; j++) {
            if (means) { // ordinal
                Z[off++] = (xi[j] - means[j]) / stds[j];
            } else { // categorical
                unsigned char idx = cat_map[j][xi[j]];
                float *emb = cat_emb[j] + (size_t)idx * E;
                for (int e = 0; e < E; e++) Z[off++] = emb[e];
            }
        }
        // hidden layer
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < D; v++) sum += Z[v] * W1[(size_t)v * H + u];
            h[u] = sum > 0 ? sum : 0;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(size_t)u * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```