```hypothesis
Family: label-xlinear (Linear with Top-K Categorical Crosses).
Why: Adult income has strong feature interactions (e.g., education×occupation, marital-status×relationship) that linear models miss. Adding explicit crosses for the top-K categorical pairs selected by mutual information on the tuning split captures these with minimal parameter overhead (~20 crosses × 2 classes × 256 buckets = 10K params) and inference cost (one hash + 2 FMAs per cross).
Failure: Dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2× label-linear.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
MAX_CROSSES = 20
MAGIC = 0x584C4E52  # 'XLNR'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def mutual_info(xi, xj, y, n_vals=256):
    n = len(y)
    joint = np.zeros((n_vals, n_vals, 2), dtype=np.int64)
    np.add.at(joint, (xi, xj, y), 1)
    p_joint = joint / n
    p_xi_xj = p_joint.sum(axis=2)
    p_y = p_joint.sum(axis=(0, 1))
    mi = 0.0
    for c in range(2):
        py = p_y[c]
        if py == 0: continue
        pxixj = p_xi_xj
        pxi_xj_y = p_joint[:, :, c]
        mask = (pxi_xj_y > 0) & (pxixj > 0)
        mi += np.sum(pxi_xj_y[mask] * np.log(pxi_xj_y[mask] / (pxixj[mask] * py)))
    return mi

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    
    n_all = len(X_all)
    n_tune = n_all // 5
    n_train_sel = n_all - n_tune
    
    X_tune = X_all[n_train_sel:]
    y_tune = y_all[n_train_sel:]
    
    cat_features = [j for j, t in enumerate(types) if t == "categorical"]
    pairs = []
    for idx_i, i in enumerate(cat_features):
        for j in cat_features[idx_i + 1:]:
            mi = mutual_info(X_tune[:, i], X_tune[:, j], y_tune)
            pairs.append((mi, i, j))
    pairs.sort(key=lambda x: -x[0])
    cross_indices = [(i, j) for _, i, j in pairs[:MAX_CROSSES]]
    
    enc = []
    for j, t in enumerate(types):
        v = X_all[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X_all[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    
    orig_dim = sum(E.shape[1] for E in enc)
    n = n_all
    cross_dim = len(cross_indices) * 256
    total_dim = orig_dim + cross_dim
    
    Z = np.zeros((n, total_dim), dtype=np.float32)
    off = 0
    for j, E in enumerate(enc):
        dim = E.shape[1]
        Z[:, off:off + dim] = E[X_all[:, j]]
        off += dim
    for idx, (i, j) in enumerate(cross_indices):
        hash_vals = ((X_all[:, i].astype(np.uint16) * 257 + X_all[:, j].astype(np.uint16)) & 255).astype(np.int64)
        base = orig_dim + idx * 256
        Z[np.arange(n), base + hash_vals] = 1.0
    
    y = y_all
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (total_dim, C)) * math.sqrt(6.0 / total_dim)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    
    d_total = d + len(cross_indices)
    T = np.zeros((d_total, 256, C), dtype=np.float32)
    off = 0
    for j, E in enumerate(enc):
        dim = E.shape[1]
        T[j] = (E @ W[off:off + dim]).astype(np.float32)
        off += dim
    for idx in range(len(cross_indices)):
        T[d + idx] = W[orig_dim + idx * 256: orig_dim + (idx + 1) * 256]
    
    header = struct.pack("<5i", MAGIC, d, 0, C, len(cross_indices))
    pairs_data = b""
    for i, j in cross_indices:
        pairs_data += struct.pack("<2i", i, j)
    out = header + pairs_data + T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Cross Linear (label-xlinear) for label tasks: ./infer weights.bin in.rec N */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    uint8_t *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x584C4E52) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_orig = hd[1], H = hd[2], C = hd[3], num_crosses = hd[4];
    if (H != 0 || C < 1 || C > 256) { fprintf(stderr, "bad weights header\n"); return 3; }
    
    int d_total = d_orig + num_crosses;
    int pairs_size = num_crosses * 2 * 4;
    int T_size = d_total * 256 * C * 4;
    int b_size = C * 4;
    long expected = 20 + pairs_size + T_size + b_size;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    int32_t *pairs = (int32_t *)(wb + 20);
    float *T = (float *)(wb + 20 + pairs_size);
    float *b = (float *)(wb + 20 + pairs_size + T_size);
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d_orig) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d_orig); return 3; }
        
        for (int c = 0; c < C; c++) acc[c] = b[c];
        
        for (int j = 0; j < d_orig; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        
        for (int idx = 0; idx < num_crosses; idx++) {
            int fi = pairs[idx * 2];
            int fj = pairs[idx * 2 + 1];
            uint8_t vi = xi[fi];
            uint8_t vj = xi[fj];
            uint8_t hash = (vi * 257 + vj) & 0xFF;
            const float *t = T + ((long)(d_orig + idx) * 256 + hash) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```