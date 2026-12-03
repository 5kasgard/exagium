```hypothesis
Factorization Machines (FM) model pairwise feature interactions via low-rank embeddings, which is ideal for the Adult dataset's mix of ordinal and categorical features. It should outperform label-linear (0.8524) by capturing non-linear interactions while keeping inference cost O(d*k) with k=8 (≈14*8=112 multiply-adds per item), far cheaper than label-mlp16 or label-gbdt. If dev accuracy does not exceed 0.855, the family is not worthwhile.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
GRID = [
    {"k": 8, "lr": 0.01, "L2": 1e-4, "batch": 64, "epochs": 30},
    {"k": 16, "lr": 0.01, "L2": 1e-4, "batch": 64, "epochs": 30},
    {"k": 8, "lr": 0.005, "L2": 1e-4, "batch": 64, "epochs": 30},
    {"k": 8, "lr": 0.01, "L2": 1e-3, "batch": 64, "epochs": 30},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def build_encoding(X, types):
    d = X.shape[1]
    info = []
    base_dims = []
    D = 0
    for j in range(d):
        col = X[:, j]
        if types[j] == "ordinal":
            mu = col.mean()
            sd = col.std() or 1.0
            base_dims.append(D)
            info.append({"type": 0, "mean": float(mu), "std": float(sd)})
            D += 1
        else:
            vals = np.unique(col)
            vals = vals[vals != 255]
            num_cats = len(vals)
            mp = np.full(256, -1, dtype=np.int16)
            for idx, v in enumerate(vals):
                mp[v] = idx
            base_dims.append(D)
            info.append({"type": 1, "vals": vals.astype(np.uint8), "map": mp})
            D += num_cats
    return info, D, np.array(base_dims, dtype=np.int32)

def encode(X, info, base_dims, D):
    n = X.shape[0]
    Z = np.zeros((n, D), dtype=np.float32)
    for j, inf in enumerate(info):
        col = X[:, j]
        base = base_dims[j]
        if inf["type"] == 0:
            Z[:, base] = (col.astype(np.float32) - inf["mean"]) / inf["std"]
        else:
            for idx, v in enumerate(inf["vals"]):
                Z[col == v, base + idx] = 1.0
    return Z

def train_fm(Z, y, k, lr, L2, batch, epochs, seed):
    n, D = Z.shape
    rng = np.random.default_rng(seed)
    w0 = 0.0
    w = np.zeros(D, np.float32)
    V = rng.normal(0, 0.01, (D, k)).astype(np.float32)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    V_norm_sq = np.sum(V*V, axis=1)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            Zbs = Z[idx]
            ybs = y[idx]
            bsz = len(idx)
            linear = Zbs @ w
            ZV = Zbs @ V
            Z_sq = Zbs * Zbs
            ZV_sq = Z_sq @ V_norm_sq
            sum_v_sq = np.sum(ZV*ZV, axis=1)
            inter = 0.5 * (sum_v_sq - ZV_sq)
            logits = w0 + linear + inter
            probs = 1.0 / (1.0 + np.exp(-logits))
            dlogits = probs - ybs
            dw0 = dlogits.mean()
            dw = (Zbs.T @ dlogits) / bsz + L2 * w
            d_inter = dlogits * 0.5
            S = ZV
            term1 = Zbs.T @ (d_inter[:, None] * S)
            term2 = V * ( (Z_sq.T @ d_inter)[:, None] )
            dV = (term1 - term2) / bsz + L2 * V
            t += 1
            m_w0 = beta1*m_w0 + (1-beta1)*dw0
            v_w0 = beta2*v_w0 + (1-beta2)*dw0*dw0
            w0 -= lr * (m_w0/(1-beta1**t)) / (np.sqrt(v_w0/(1-beta2**t)) + eps)
            m_w = beta1*m_w + (1-beta1)*dw
            v_w = beta2*v_w + (1-beta2)*dw*dw
            w -= lr * (m_w/(1-beta1**t)) / (np.sqrt(v_w/(1-beta2**t)) + eps)
            m_V = beta1*m_V + (1-beta1)*dV
            v_V = beta2*v_V + (1-beta2)*dV*dV
            V -= lr * (m_V/(1-beta1**t)) / (np.sqrt(v_V/(1-beta2**t)) + eps)
            V_norm_sq = np.sum(V*V, axis=1)
    return w0, w, V

def eval_fm(Z, y, w0, w, V):
    linear = Z @ w
    ZV = Z @ V
    Z_sq = Z * Z
    V_norm_sq = np.sum(V*V, axis=1)
    ZV_sq = Z_sq @ V_norm_sq
    inter = 0.5 * (np.sum(ZV*ZV, axis=1) - ZV_sq)
    logits = w0 + linear + inter
    return np.mean((logits > 0) == y)

def write_weights(path, types, info, base_dims, D, k, w0, w, V):
    d = len(types)
    with open(path, "wb") as f:
        f.write(struct.pack("<iiiii", 0x464D4C31, d, k, D, d))
        for j, inf in enumerate(info):
            if inf["type"] == 0:
                f.write(struct.pack("<iiff", 0, base_dims[j], inf["mean"], inf["std"]))
            else:
                vals = inf["vals"]
                nc = len(vals)
                f.write(struct.pack("<iii", 1, nc, base_dims[j]))
                f.write(vals.tobytes())
                f.write(inf["map"].astype(np.int16).tobytes())
        f.write(struct.pack("<f", w0))
        f.write(w.astype(np.float32).tobytes())
        f.write(V.astype(np.float32).tobytes())

def main():
    card = json.load(open(sys.argv[1]))
    types = card["input"]["types"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], np.int64)
    n = X.shape[0]
    split = int(n * 0.8)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    best_acc = -1
    best_params = None
    best_info = None
    best_base = None
    best_D = None

    for i, params in enumerate(GRID):
        info, D, base = build_encoding(X_tr, types)
        Z_tr = encode(X_tr, info, base, D)
        Z_va = encode(X_va, info, base, D)
        w0, w, V = train_fm(Z_tr, y_tr, params["k"], params["lr"], params["L2"],
                            params["batch"], params["epochs"], SEED + i)
        acc = eval_fm(Z_va, y_va, w0, w, V)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_info = info
            best_base = base
            best_D = D

    info, D, base = build_encoding(X, types)
    Z = encode(X, info, base, D)
    w0, w, V = train_fm(Z, y, best_params["k"], best_params["lr"], best_params["L2"],
                        best_params["batch"], best_params["epochs"], SEED)
    write_weights(sys.argv[4], types, info, base, D, best_params["k"], w0, w, V)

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
    int32_t *hd = (int32_t*)wb;
    if (hd[0] != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], k = hd[2], D = hd[3], nfeat = hd[4];
    if (nfeat != d) { fprintf(stderr, "feature count mismatch\n"); return 3; }

    unsigned char *p = wb + 20;
    int *ftype = malloc(d*sizeof(int));
    int *fbase = malloc(d*sizeof(int));
    float *fmean = malloc(d*sizeof(float));
    float *fstd = malloc(d*sizeof(float));
    int *fncats = malloc(d*sizeof(int));
    uint8_t **fvals = malloc(d*sizeof(uint8_t*));
    int16_t **fmap = malloc(d*sizeof(int16_t*));

    for (int j=0;j<d;j++) {
        int type = *(int32_t*)p; p+=4;
        ftype[j]=type;
        if (type==0) {
            fbase[j] = *(int32_t*)p; p+=4;
            fmean[j] = *(float*)p; p+=4;
            fstd[j]  = *(float*)p; p+=4;
        } else {
            int nc = *(int32_t*)p; p+=4;
            fbase[j] = *(int32_t*)p; p+=4;
            fncats[j]=nc;
            fvals[j] = malloc(nc);
            memcpy(fvals[j], p, nc); p+=nc;
            fmap[j] = malloc(256*sizeof(int16_t));
            memcpy(fmap[j], p, 256*sizeof(int16_t)); p+=256*sizeof(int16_t);
        }
    }

    long expected = p - wb;
    expected += 4 + 4*D + 4*D*k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float w0 = *(float*)p; p+=4;
    float *w = (float*)p; p += D*sizeof(float);
    float *V = (float*)p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(k*sizeof(float));
    unsigned char *out = malloc(N);

    for (long i=0;i<N;i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float linear_sum = 0.0f, sum_v_sq = 0.0f;
        memset(sum_v, 0, k*sizeof(float));
        for (int j=0;j<d;j++) {
            uint8_t byte = xi[j];
            if (ftype[j]==0) {
                float z = (byte - fmean[j]) / fstd[j];
                int dim = fbase[j