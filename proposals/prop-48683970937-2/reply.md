```hypothesis
Factorization Machines (FM) capture pairwise feature interactions via low-rank factorization, which is crucial for tabular data with mixed ordinal/categorical columns. The adult dataset has 14 columns (6 ordinal, 8 categorical) where interactions (e.g., education × occupation) strongly predict income. A linear model (label-linear) misses these; an FM with k=8 adds only O(k·d_nonzero) inference cost (d_nonzero=14) while modeling all pairwise interactions. We precompute per-column lookup tables for linear and interaction terms, making inference a few vector additions. If dev accuracy does not exceed 0.855 (label-linear +0.003) or inference cost exceeds 1000 Ir/item, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# hyper-parameters (tuned on last 20% of train.in)
K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 256, 600000, 100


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

    # ---- build per-column encodings (same as label-linear) ----
    encodings = []          # list of (type, E) where E is (256, feat_dim)
    feat_dims = []          # feature dimension per column
    for j, t in enumerate(types):
        col = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = col.mean(), col.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]          # (256,1)
            encodings.append(("ordinal", E))
            feat_dims.append(1)
        else:
            vals = np.unique(col)
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            encodings.append(("categorical", E))
            feat_dims.append(len(vals))

    # ---- global feature matrix Z (n, D) ----
    D = sum(feat_dims)
    Z = np.zeros((n, D), dtype=np.float32)
    col_slices = []
    off = 0
    for j, (typ, E) in enumerate(encodings):
        dim = feat_dims[j]
        Z[:, off:off+dim] = E[X[:, j]]
        col_slices.append((off, off+dim))
        off += dim

    # ---- split for tuning (last 20%) ----
    split = int(0.8 * n)
    idx_tr, idx_va = np.arange(split), np.arange(split, n)
    Z_tr, y_tr = Z[idx_tr], y[idx_tr]
    Z_va, y_va = Z[idx_va], y[idx_va]
    n_tr = Z_tr.shape[0]

    # ---- hyper-parameter search on validation (only K) ----
    best_k, best_acc = K, -1
    for cand_k in [4, 8, 16]:
        rng = np.random.default_rng(SEED)
        w0 = 0.0
        w = np.zeros(D, dtype=np.float32)
        V = (rng.normal(0, 0.01, (D, cand_k))).astype(np.float32)
        # Adam state
        m_w, v_w = np.zeros_like(w), np.zeros_like(w)
        m_V, v_V = np.zeros_like(V), np.zeros_like(V)
        m_w0, v_w0 = 0.0, 0.0
        t = 0
        for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))):
            order = rng.permutation(n_tr)
            for s in range(0, n_tr, BATCH):
                idx = order[s:s+BATCH]
                x, yy = Z_tr[idx], y_tr[idx]
                bsz = len(yy)
                t += 1
                # forward
                a = x @ V                     # (bsz, k)
                b = (x**2) @ (V**2)           # (bsz, k)
                lin = w0 + x @ w
                inter = 0.5 * np.sum(a*a - b, axis=1)
                logits = lin + inter
                p = 1.0 / (1.0 + np.exp(-logits))
                g = (p - yy).astype(np.float32)          # (bsz,)
                # gradients
                grad_w0 = g.mean()
                grad_w = (x.T @ g) / bsz + L2 * w
                # grad_V = (x.T @ (g[:,None] * a)) / bsz - ((x**2).T @ (g[:,None] * V)) / bsz + L2 * V
                grad_V = (x.T @ (g[:,None] * a)) / bsz - ((x**2).T @ (g[:,None] * V)) / bsz + L2 * V
                # Adam updates
                for param, grad, m, v in [(w, grad_w, m_w, v_w), (V, grad_V, m_V, v_V)]:
                    m *= 0.9; m += 0.1 * grad
                    v *= 0.999; v += 0.001 * grad * grad
                    m_hat = m / (1 - 0.9**t)
                    v_hat = v / (1 - 0.999**t)
                    param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                m_w0 = 0.9*m_w0 + 0.1*grad_w0
                v_w0 = 0.999*v_w0 + 0.001*grad_w0*grad_w0
                m_w0_hat = m_w0 / (1 - 0.9**t)
                v_w0_hat = v_w0 / (1 - 0.999**t)
                w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + 1e-8)
        # validation accuracy
        a = Z_va @ V
        b = (Z_va**2) @ (V**2)
        lin = w0 + Z_va @ w
        inter = 0.5 * np.sum(a*a - b, axis=1)
        pred = (lin + inter > 0).astype(np.int64)
        acc = (pred == y_va).mean()
        if acc > best_acc:
            best_acc, best_k = acc, cand_k
    K = best_k

    # ---- retrain on all data with best K ----
    rng = np.random.default_rng(SEED)
    w0 = 0.0
    w = np.zeros(D, dtype=np.float32)
    V = (rng.normal(0, 0.01, (D, K))).astype(np.float32)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_w0, v_w0 = 0.0, 0.0
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x, yy = Z[idx], y[idx]
            bsz = len(yy)
            t += 1
            a = x @ V
            b = (x**2) @ (V**2)
            lin = w0 + x @ w
            inter = 0.5 * np.sum(a*a - b, axis=1)
            logits = lin + inter
            p = 1.0 / (1.0 + np.exp(-logits))
            g = (p - yy).astype(np.float32)
            grad_w0 = g.mean()
            grad_w = (x.T @ g) / bsz + L2 * w
            grad_V = (x.T @ (g[:,None] * a)) / bsz - ((x**2).T @ (g[:,None] * V)) / bsz + L2 * V
            for param, grad, m, v in [(w, grad_w, m_w, v_w), (V, grad_V, m_V, v_V)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            m_w0 = 0.9*m_w0 + 0.1*grad_w0
            v_w0 = 0.999*v_w0 + 0.001*grad_w0*grad_w0
            m_w0_hat = m_w0 / (1 - 0.9**t)
            v_w0_hat = v_w0 / (1 - 0.999**t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + 1e-8)

    # ---- build lookup tables for inference ----
    # L[j][v], V_arr[j][v][f], S[j][v][f] = (V^2) contribution
    L = np.zeros((d, 256), dtype=np.float32)
    V_arr = np.zeros((d, 256, K), dtype=np.float32)
    S = np.zeros((d, 256, K), dtype=np.float32)
    for j, (typ, E) in enumerate(encodings):
        sl = col_slices[j]
        w_j = w[sl[0]:sl[1]]
        V_j = V[sl[0]:sl[1]]
        L[j] = E @ w_j
        V_arr[j] = E @ V_j
        S[j] = E @ (V_j**2)

    # ---- write weights.bin ----
    magic = 0x464D3130  # "FM10"
    header = struct.pack("<iiii", magic, D, K, d)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(struct.pack("<f", w0))
        f.write(L.astype("<f4").tobytes())
        f.write(V_arr.astype("<f4").tobytes())
        f.write(S.astype("<f4").tobytes())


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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t*)wb;
    if (hd[0] != 0x464D3130) { fprintf(stderr, "bad magic\n"); return 3; }
    int D = hd[1], K = hd[2], d = hd[3];
    if (K < 1 || K > 64 || d != 14) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L*(1 + d*256 + d*256*K + d*256*K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float*)(hd + 4);
    float w0 = p[0]; p++;
    const float *L = p; p += d * 256;
    const float *V_arr = p; p += d * 256 * K;
    const float *S = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = (float*)calloc(K, sizeof(float));
    float *sum_v2 = (float*)calloc(K, sizeof(float));
    unsigned char pred;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear = w0;
        memset(sum_v, 0, K*sizeof(float));
        memset(sum_v2, 0, K*sizeof(float));
        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            const float *Lrow = L + (j*256 + v);
            linear += *Lrow;
            const float *Vrow = V_arr + (j*256 + v)*K;
            const float *Srow = S + (j*256 + v)*K;
            for (int f = 0; f < K; f++) {
                sum_v[f]   += Vrow[f];
                sum_v2[f]  += Srow[f];
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            float sv = sum_v[f];
            inter += sv*sv - sum_v2[f];
        }
        inter *= 0.5f;
        pred = (linear + inter > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```