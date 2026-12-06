```hypothesis
Factorization Machine (FM) with rank-8 interactions on the same per-column encoding as label-linear.
Captures pairwise feature interactions that the linear model misses; 14 columns × 256 values × (1+8) floats ≈ 130 kB weights.
Should beat 0.8524 dev accuracy; if it does not, or if inference cost exceeds ~2× label-linear, the idea fails.
```
```python
import json, math, struct, sys

import numpy as np

# hyper-parameters chosen on tuning split (last 20% of train.in)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
RANK = 8          # FM rank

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
    n, d_orig = X.shape
    types = card["input"]["types"]

    # split: last 20% for tuning
    split = int(n * 0.8)
    idx_train = np.arange(split)
    idx_val = np.arange(split, n)

    # build encoders exactly like label-linear
    enc = []
    enc_dim = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v[idx_train].mean(), v[idx_train].std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # (256,1)
        else:
            vals = np.unique(X[idx_train, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E)
        enc_dim.append(E.shape[1])

    d_enc = sum(enc_dim)
    # precompute full encoded matrix Z (n, d_enc)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

    # candidate ranks to try on validation
    best_rank, best_acc = RANK, -1.0
    for k in (4, 8, 16):
        # train on first 80%
        Ztr, ytr = Z[idx_train], y[idx_train]
        ntr = Ztr.shape[0]
        rng = np.random.default_rng(SEED)
        w = np.zeros(d_enc, np.float32)
        V = (rng.normal(0, 0.01, (d_enc, k)) * math.sqrt(2.0 / d_enc)).astype(np.float32)
        bias = 0.0
        state_w = (np.zeros_like(w), np.zeros_like(w))
        state_V = (np.zeros_like(V), np.zeros_like(V))
        t = 0
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / ntr))
        for _ in range(epochs):
            order = rng.permutation(ntr)
            for s in range(0, ntr, BATCH):
                idx = order[s:s+BATCH]
                z, yy = Ztr[idx], ytr[idx]
                # forward
                s_vec = z @ V
                term1 = (s_vec * s_vec).sum(axis=1)
                term2 = ((z * z) @ (V * V)).sum(axis=1)
                inter = 0.5 * (term1 - term2)
                logit = bias + z @ w + inter
                p = 1.0 / (1.0 + np.exp(-logit))
                g = (p - yy).astype(np.float32)          # dL/dlogit
                # gradients
                dbias = g.sum()
                dw = z.T @ g + L2 * w
                # dV = Z.T @ (g[:,None] * s_vec) - (Z^2).T @ (g[:,None] * V) + L2 * V
                g_exp = g[:, None]
                dV = z.T @ (g_exp * s_vec) - (z * z).T @ (g_exp * V) + L2 * V
                # Adam updates
                t += 1
                for param, grad, (m, v) in [(w, dw, state_w), (V, dV, state_V)]:
                    m *= 0.9; m += 0.1 * grad
                    v *= 0.999; v += 0.001 * grad * grad
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                # bias
                bias -= LR * dbias / len(idx)   # simple SGD for bias

        # validate
        Zv, yv = Z[idx_val], y[idx_val]
        s_vec = Zv @ V
        term1 = (s_vec * s_vec).sum(axis=1)
        term2 = ((Zv * Zv) @ (V * V)).sum(axis=1)
        inter = 0.5 * (term1 - term2)
        logit = bias + Zv @ w + inter
        pred = (logit > 0).astype(np.int64)
        acc = (pred == yv).mean()
        if acc > best_acc:
            best_acc, best_rank = acc, k

    # retrain on all data with best_rank
    k = best_rank
    rng = np.random.default_rng(SEED)
    w = np.zeros(d_enc, np.float32)
    V = (rng.normal(0, 0.01, (d_enc, k)) * math.sqrt(2.0 / d_enc)).astype(np.float32)
    bias = 0.0
    state_w = (np.zeros_like(w), np.zeros_like(w))
    state_V = (np.zeros_like(V), np.zeros_like(V))
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            s_vec = z @ V
            term1 = (s_vec * s_vec).sum(axis=1)
            term2 = ((z * z) @ (V * V)).sum(axis=1)
            inter = 0.5 * (term1 - term2)
            logit = bias + z @ w + inter
            p = 1.0 / (1.0 + np.exp(-logit))
            g = (p - yy).astype(np.float32)
            dbias = g.sum()
            dw = z.T @ g + L2 * w
            g_exp = g[:, None]
            dV = z.T @ (g_exp * s_vec) - (z * z).T @ (g_exp * V) + L2 * V
            t += 1
            for param, grad, (m, v) in [(w, dw, state_w), (V, dV, state_V)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            bias -= LR * dbias / len(idx)

    # build per-original-feature lookup tables: lin[14][256], fac[14][256][k]
    lin = np.zeros((d_orig, 256), dtype=np.float32)
    fac = np.zeros((d_orig, 256, k), dtype=np.float32)
    off = 0
    for j in range(d_orig):
        E = enc[j]
        dim = enc_dim[j]
        w_j = w[off:off+dim]
        V_j = V[off:off+dim]
        lin[j] = E @ w_j
        fac[j] = E @ V_j
        off += dim

    # write weights.bin
    magic = 0x464D3130  # 'FM10'
    out = struct.pack("<4i", magic, d_orig, k, 1)  # 1 = binary FM
    out += struct.pack("<f", bias)
    out += lin.astype("<f4").tobytes()
    out += fac.astype("<f4").tobytes()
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3130) { fprintf(stderr, "bad magic\n"); return 3; }
    int d_orig = hd[1], K = hd[2], dummy = hd[3];
    if (d_orig != 14 || K <= 0 || K > 64 || dummy != 1) { fprintf(stderr, "bad header\n"); return 3; }
    float bias = *(float *)(hd + 4);
    const float *lin = (const float *)(hd + 5);                        // [14][256]
    const float *fac = lin + 14 * 256;                                 // [14][256][K]
    long expected = 20 + (14 * 256 + 14 * 256 * K) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = calloc(K, sizeof(float));
    float *sq = calloc(K, sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, k); return 3; }
        float score = bias;
        memset(s, 0, K * sizeof(float));
        memset(sq, 0, K * sizeof(float));
        for (int j = 0; j < 14; j++) {
            unsigned char v = xi[j];
            score += lin[j * 256 + v];
            const float *f = fac + (j * 256 + v) * K;
            for (int c = 0; c < K; c++) {
                float val = f[c];
                s[c] += val;
                sq[c] += val * val;
            }
        }
        float inter = 0.0f;
        for (int c = 0; c < K; c++) inter += s[c] * s[c] - sq[c];
        score += 0.5f * inter;
        unsigned char cls = (1.0f / (1.0f + expf(-score)) > 0.5f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```