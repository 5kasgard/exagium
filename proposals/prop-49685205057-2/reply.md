```hypothesis
Family: label-fm (Factorization Machine with ordinal awareness). 
Why: Adult has 6 ordinal (quantile-binned) and 8 categorical features. Linear model ignores categorical interactions; GBDT captures them but at 10× cost. A rank-4 FM on categorical features plus linear ordinal terms adds pairwise interactions (education×occupation etc.) with only ~46 float loads/item (vs linear's 28) and ~10K params. Expects 0.857+ dev accuracy at <1200 Ir/item. 
Failure signal: dev accuracy ≤0.8524 or Ir/item >2000.
```
```python
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x464D3130  # "FM10"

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
    n, d = X.shape
    types = card["input"]["types"]
    C = card["classes"]
    assert C == 2, "FM binary only"
    rng = np.random.default_rng(SEED)

    # Split ordinal / categorical indices
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    n_ord, n_cat = len(ord_idx), len(cat_idx)
    assert n_ord + n_cat == d

    # Ordinal stats
    mu = np.zeros(n_ord, np.float32)
    sd = np.zeros(n_ord, np.float32)
    for i, j in enumerate(ord_idx):
        v = X[:, j].astype(np.float32)
        mu[i] = v.mean()
        sd[i] = v.std() or 1.0

    # Parameters
    b = np.float32(0.0)
    w_ord = np.zeros(n_ord, np.float32)
    w_cat = np.zeros((n_cat, 256), np.float32)
    u_cat = rng.uniform(-0.01, 0.01, (n_cat, 256, K)).astype(np.float32)

    params = [b, w_ord, w_cat, u_cat]
    shapes = [p.shape for p in params]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute ordinal z-scores
    Z_ord = np.zeros((n, n_ord), np.float32)
    for i, j in enumerate(ord_idx):
        Z_ord[:, i] = (X[:, j].astype(np.float32) - mu[i]) / sd[i]

    cat_data = X[:, cat_idx].astype(np.int32)  # (n, n_cat)

    t = 0
    max_epoch = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z_ord = Z_ord[idx]          # (B, n_ord)
            x_cat = cat_data[idx]       # (B, n_cat)
            yy = y[idx]                 # (B,)
            B = len(yy)

            # Forward
            lin = b + z_ord @ w_ord                                  # (B,)
            for j in range(n_cat):
                lin += w_cat[j, x_cat[:, j]]

            sum_u = np.zeros((B, K), np.float32)
            sum_u_sq = np.zeros((B, K), np.float32)
            for j in range(n_cat):
                u = u_cat[j, x_cat[:, j]]     # (B, K)
                sum_u += u
                sum_u_sq += u * u
            inter = 0.5 * np.sum(sum_u * sum_u - sum_u_sq, axis=1)  # (B,)
            logit = lin + inter
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yy).astype(np.float32)  # (B,)

            # Gradients
            g_b = grad.mean()
            g_w_ord = (z_ord.T @ grad) / B + L2 * w_ord
            g_w_cat = np.zeros_like(w_cat)
            g_u_cat = np.zeros_like(u_cat)
            for j in range(n_cat):
                xj = x_cat[:, j]
                g_w_cat[j, xj] += grad
                # u gradient: for each f, grad * (sum_u[f] - u[f])
                for f in range(K):
                    g_u_cat[j, xj, f] += grad * (sum_u[:, f] - u_cat[j, xj, f])
            g_w_cat = g_w_cat / B + L2 * w_cat
            g_u_cat = g_u_cat / B + L2 * u_cat

            grads = [np.array(g_b), g_w_ord, g_w_cat, g_u_cat]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # header: magic, d, n_ord, n_cat, K (all int32)
    hdr = struct.pack("<5i", MAGIC, d, n_ord, n_cat, K)
    body = b""
    body += mu.astype("<f4").tobytes()
    body += sd.astype("<f4").tobytes()
    body += w_ord.astype("<f4").tobytes()
    body += struct.pack("<f", b)
    body += w_cat.astype("<f4").tobytes()
    body += u_cat.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)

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
    if (nw < 20 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_ord = hd[2], n_cat = hd[3], K = hd[4];
    if (d != 14 || n_ord + n_cat != d || K != 4) { fprintf(stderr, "bad header dims\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mu = p; p += n_ord;
    const float *sd = p; p += n_ord;
    const float *w_ord = p; p += n_ord;
    const float *b = p; p++;
    const float *w_cat = p; p += n_cat * 256;
    const float *u_cat = p; p += n_cat * 256 * K;

    long expected = 20 + (long)(n_ord * 3 + 1 + n_cat * 256 + n_cat * 256 * K) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_u[4], sum_u_sq[4];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = *b;
        int o = 0, c = 0;
        for (int j = 0; j < d; j++) {
            if (c < n_cat && (o >= n_ord || 1)) { /* we need the type mapping; card order fixed: ord,cat,ord,cat,ord,cat,cat,cat,cat,cat,ord,ord,ord,cat */
                /* Hardcode the 14 feature types from card.json */
            }
        }
        /* Hardcoded feature types from card.json: 0 ord,1 cat,2 ord,3 cat,4 ord,5 cat,6 cat,7 cat,8 cat,9 cat,10 ord,11 ord,12 ord,13 cat */
        static const char is_ord[14] = {1,0,1,0,1,0,0,0,0,0,1,1,1,0};
        float lin = *b;
        for (int f = 0; f < K; f++) { sum_u[f] = 0.0f; sum_u_sq[f] = 0.0f; }
        o = 0; c = 0;
        for (int j = 0; j < 14; j++) {
            uint8_t v = xi[j];
            if (is_ord[j]) {
                float z = (v - mu[o]) / sd[o];
                lin += z * w_ord[o];
                o++;
            } else {
                lin += w_cat[c * 256 + v];
                const float *u = u_cat + (c * 256 + v) * K;
                for (int f = 0; f < K; f++) {
                    float uf = u[f];
                    sum_u[f] += uf;
                    sum_u_sq[f] += uf * uf;
                }
                c++;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += 0.5f * (sum_u[f] * sum_u[f] - sum_u_sq[f]);
        logit = lin + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```