```hypothesis
Factorization machines (FM) capture pairwise feature interactions via low-rank embeddings, which are crucial for tabular data with high-cardinality categorical features like Adult. They often outperform linear models while keeping inference cost O(D·k) with small rank k. If dev accuracy does not exceed label-linear (0.8524), the family does not justify its added complexity.
```

```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: ordinal -> z-scored continuous; categorical -> one-hot over training values.
FM: w0 + sum w_i x_i + 0.5 sum_f [(sum_i v_{i,f} x_i)^2 - sum_i v_{i,f}^2 x_i^2].
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x464D4C31, d, D, k; per-feature encoding; float32 w0, w[D], V[D*k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
RANKS = [4, 8, 16]
LRS = [1e-3, 3e-3]
L2S = [1e-4, 1e-3]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def build_encoding(X, types):
    enc = []
    for j, t in enumerate(types):
        col = X[:, j]
        if t == "ordinal":
            mu = col.mean()
            sd = col.std()
            if sd == 0:
                sd = 1.0
            enc.append(("ord", mu, sd))
        else:
            vals = np.unique(col)
            mp = np.full(256, 255, dtype=np.uint8)
            mp[vals] = np.arange(len(vals), dtype=np.uint8)
            enc.append(("cat", len(vals), mp))
    return enc

def expand(X, enc):
    n = X.shape[0]
    parts = []
    for j, e in enumerate(enc):
        if e[0] == "ord":
            mu, sd = e[1], e[2]
            z = (X[:, j].astype(np.float32) - mu) / sd
            parts.append(z[:, None])
        else:
            ncat, mp = e[1], e[2]
            idx = mp[X[:, j]]
            onehot = np.zeros((n, ncat), dtype=np.float32)
            valid = idx != 255
            onehot[valid, idx[valid]] = 1.0
            parts.append(onehot)
    return np.concatenate(parts, axis=1)

def fm_forward(Z, w0, w, V, k):
    n, D = Z.shape
    lin = w0 + Z @ w
    if k == 0:
        return lin
    ZV = Z @ V  # (n, k)
    sum_sq = np.sum(ZV * ZV, axis=1)
    Z_sq = Z * Z
    V_sq = V * V
    sum_v_sq_x_sq = Z_sq @ V_sq
    inter = 0.5 * (sum_sq - sum_v_sq_x_sq)
    return lin + inter

def fm_backward(Z, y, w0, w, V, k, logits):
    n, D = Z.shape
    p = 1.0 / (1.0 + np.exp(-logits))
    g = (p - y).astype(np.float32)  # (n,)
    gw0 = g.mean()
    gw = (Z.T @ g) / n
    if k == 0:
        return gw0, gw, None
    ZV = Z @ V
    gV = np.zeros_like(V)
    for f in range(k):
        s = ZV[:, f]
        coeff = g * (s - V[:, f] * Z)  # (n,)
        gV[:, f] = (Z.T @ coeff) / n
    return gw0, gw, gV

def train_fm(Z, y, k, lr, l2, batch, epochs, rng):
    n, D = Z.shape
    w0 = 0.0
    w = np.zeros(D, np.float32)
    V = (rng.uniform(-1, 1, (D, k)) * math.sqrt(6.0 / (D + k))).astype(np.float32)
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            z, yy = Z[idx], y[idx]
            logits = fm_forward(z, w0, w, V, k)
            gw0, gw, gV = fm_backward(z, yy, w0, w, V, k, logits)
            gw += l2 * w
            if k:
                gV += l2 * V
            t += 1
            b1c = 1 - 0.9**t
            b2c = 1 - 0.999**t
            m_w0 = 0.9*m_w0 + 0.1*gw0
            v_w0 = 0.999*v_w0 + 0.001*gw0*gw0
            w0 -= lr * (m_w0/b1c) / (math.sqrt(v_w0/b2c) + 1e-8)
            m_w = 0.9*m_w + 0.1*gw
            v_w = 0.999*v_w + 0.001*gw*gw
            w -= lr * (m_w/b1c) / (np.sqrt(v_w/b2c) + 1e-8)
            if k:
                m_V = 0.9*m_V + 0.1*gV
                v_V = 0.999*v_V + 0.001*gV*gV
                V -= lr * (m_V/b1c) / (np.sqrt(v_V/b2c) + 1e-8)
    return w0, w, V

def eval_acc(Z, y, w0, w, V, k):
    logits = fm_forward(Z, w0, w, V, k)
    pred = (logits > 0).astype(np.int64)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    n = X.shape[0]
    enc = build_encoding(X, types)
    Z = expand(X, enc)
    D = Z.shape[1]
    tune_sz = int(0.2 * n)
    idx_tr = np.arange(n - tune_sz)
    idx_te = np.arange(n - tune_sz, n)
    Z_tr, y_tr = Z[idx_tr], y[idx_tr]
    Z_te, y_te = Z[idx_te], y[idx_te]
    best_acc = -1.0
    best_cfg = None
    best_model = None
    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(idx_tr)))
    for k in RANKS:
        for lr in LRS:
            for l2 in L2S:
                m_rng = np.random.default_rng(SEED)
                w0, w, V = train_fm(Z_tr, y_tr, k, lr, l2, BATCH, epochs, m_rng)
                acc = eval_acc(Z_te, y_te, w0, w, V, k)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (k, lr, l2)
                    best_model = (w0, w, V)
    k, lr, l2 = best_cfg
    final_rng = np.random.default_rng(SEED)
    w0, w, V = train_fm(Z, y, k, lr, l2, BATCH, min(MAX_EPOCHS, math.ceil(SAMPLES / n)), final_rng)
    # pack weights
    # magic, d, D, k
    out = struct.pack("<4i", 0x464D4C31, X.shape[1], D, k)
    # per feature encoding
    for e in enc:
        if e[0] == "ord":
            out += struct.pack("<bff", 0, e[1], e[2])
        else:
            ncat, mp = e[1], e[2]
            out += struct.pack("<bi", 1, ncat)
            out += mp.tobytes()
    # model
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    if k:
        out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output: 1 byte class (0/1). */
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

typedef struct { int type; float mu, sd; int ncat; uint8_t map[256]; } FeatEnc;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    uint32_t *hd = (uint32_t*)wb;
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], k = hd[3];
    if (d != 14) { fprintf(stderr, "unexpected d=%d\n", d); return 3; }

    unsigned char *p = wb + 16;
    FeatEnc *enc = calloc(d, sizeof(FeatEnc));
    for (int j = 0; j < d; j++) {
        enc[j].type = *p++;
        if (enc[j].type == 0) {
            enc[j].mu = *(float*)p; p += 4;
            enc[j].sd = *(float*)p; p += 4;
        } else {
            enc[j].ncat = *(int32_t*)p; p += 4;
            memcpy(enc[j].map, p, 256); p += 256;
        }
    }
    float w0 = *(float*)p; p += 4;
    float *w = (float*)p; p += D * 4;
    float *V = k ? (float*)p : NULL;

    float *Z = malloc(D * sizeof(float));
    float *ZV = k ? malloc(k * sizeof(float)) : NULL;
    float *V_sq = k ? malloc(D * k * sizeof(float)) : NULL;
    if (k) {
        for (int i = 0; i < D*k; i++) V_sq[i] = V[i] * V[i];
    }

    for (long i = 0; i < N; i++) {
        uint32_t reclen; const unsigned char *xi = next_rec(x, nx, &pos, &reclen);
        if (reclen != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, reclen, d); return 3; }
        int zidx = 0;
        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            if (enc[j].type == 0) {
                Z[zidx++] = (v - enc[j].mu) / enc[j].sd;
            } else {
                uint8_t cat = enc[j].map[v];
                for (int c = 0; c < enc[j].ncat; c++) {
                    Z[zidx++] = (cat == c && cat != 255) ? 1.0f : 0.0f;
                }
            }
        }
        if (zidx != D) { fprintf(stderr, "expansion size mismatch\n"); return 3; }
        float lin = w0;
        for (int i = 0; i < D; i++) lin += w[i] * Z[i];
        float inter = 0.0f;
        if (k) {
            for (int f = 0; f < k; f++) ZV[f] = 0.0f;
            for (int i = 0; i < D; i++) {
                if (Z[i] == 0.0f) continue;
                float zi = Z[i];
                for (int f = 0; f < k; f++) ZV[f] += zi * V[i*k + f];
            }
            float sum_sq = 0.0f, sum_v_sq_x_sq = 0.0f;
            for (int f = 0; f < k; f++) sum_sq += ZV[f] * ZV[f];
            for (int i = 0; i < D; i++) {
                if (Z[i] == 0.0f) continue;
                float zi2 = Z[i] * Z[i];
                for (int f = 0; f < k; f++) sum_v_sq_x_sq += zi2 * V_sq[i*k + f];
            }
            inter = 0.5f * (sum_sq - sum_v_sq_x_sq);
        }
        float logit = lin + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```