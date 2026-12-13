```hypothesis
Family: label-fm (factorization machine with per-feature embeddings).
Why: Adult has strong pairwise interactions (education×occupation, marital×sex) that a linear model misses. A low-rank FM (K=8) captures these with O(d·K) extra parameters, keeping inference fast (~2× label-linear) while approaching GBDT accuracy.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 2500 (label-mlp16 territory).
```

```python
"""label-fm: Factorization Machine for tabular classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Encoding: ordinal -> z-scored (1 dim), categorical -> one-hot over training values + unseen (dim = n_cat+1).
Model: logit_c = w0_c + Σ_j z_j·W_lin[j,c] + ½ Σ_k ( (Σ_j z_j·V[j,k,c])² - Σ_j z_j·V[j,k,c]² )
where z_j is the encoded vector for feature j. K=8 embedding size.
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Export: magic=0x464D3132, d, K, C, w0[C], T_lin[d][256][C], T_emb[d][256][K][C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # Build per-feature encoding matrices E_j: (256, dim_j)
    E_list, dims, offsets = [], [], []
    off = 0
    for j, t in enumerate(types):
        col = X[:, j].astype(np.int32)
        if t == "ordinal":
            mu, sd = col.mean(), col.std() or 1.0
            E = ((np.arange(256, dtype=np.float32) - mu) / sd)[:, None]  # (256,1)
            dims.append(1)
        else:
            cats = np.unique(col)
            ncat = len(cats)
            E = np.zeros((256, ncat + 1), dtype=np.float32)
            cat_to_idx = {c: i for i, c in enumerate(cats)}
            for b in range(256):
                if b in cat_to_idx:
                    E[b, cat_to_idx[b]] = 1.0
                else:
                    E[b, ncat] = 1.0  # unseen
            dims.append(ncat + 1)
        offsets.append(off)
        off += dims[-1]
        E_list.append(E)
    D = off

    # Build full encoded matrix Z (n, D)
    Z = np.zeros((X.shape[0], D), dtype=np.float32)
    for j in range(d):
        Z[:, offsets[j]:offsets[j] + dims[j]] = E_list[j][X[:, j]]

    n = X.shape[0]
    # Parameters
    W_lin = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    V = (rng.uniform(-1, 1, (D, K, C)) * math.sqrt(6.0 / (D * K))).astype(np.float32)
    w0 = np.zeros(C, np.float32)
    params = [W_lin, V, w0]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bsz = len(yy)

            # Forward
            logits = np.zeros((bsz, C), np.float32)
            for c in range(C):
                lin = z @ W_lin[:, c]
                a = z @ V[:, :, c]                # (bsz, K)
                inter = 0.5 * (np.sum(a * a, axis=1) - np.sum(z @ (V[:, :, c] * V[:, :, c]), axis=1))
                logits[:, c] = w0[c] + lin + inter

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            probs /= bsz  # dL/dlogits

            # Backward
            dW_lin = np.zeros_like(W_lin)
            dV = np.zeros_like(V)
            dw0 = np.zeros_like(w0)
            for c in range(C):
                g = probs[:, c]  # (bsz,)
                dw0[c] = g.sum()
                dW_lin[:, c] = z.T @ g + L2 * W_lin[:, c]
                # dV[:,:,c] = z.T @ (g[:,None] * (a - V[:,:,c])) + L2 * V[:,:,c]
                a = z @ V[:, :, c]
                # (z.T * g[:,None]) @ (a - V[:,:,c])
                dV[:, :, c] = (z.T * g[:, None]) @ (a - V[:, :, c]) + L2 * V[:, :, c]

            grads = [dW_lin, dV, dw0]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build lookup tables
    T_lin = np.zeros((d, 256, C), dtype=np.float32)
    T_emb = np.zeros((d, 256, K, C), dtype=np.float32)
    for j in range(d):
        E = E_list[j]  # (256, dim_j)
        off = offsets[j]
        dim = dims[j]
        W_lin_j = W_lin[off:off + dim]
        V_j = V[off:off + dim]
        T_lin[j] = E @ W_lin_j
        for c in range(C):
            T_emb[j, :, :, c] = E @ V_j[:, :, c]

    # Write weights.bin
    magic = 0x464D3132
    hdr = struct.pack("<4i", magic, d, K, C)
    out = hdr + w0.astype("<f4").tobytes() + T_lin.astype("<f4").tobytes() + T_emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=14). Output: 1 byte class (argmax).
 * Weights format: magic(0x464D3132), d, K, C, w0[C], T_lin[d][256][C], T_emb[d][256][K][C] */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 16 + (size_t)C * 4 +
                      (size_t)d * 256 * C * 4 +
                      (size_t)d * 256 * K * C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expected); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *T_lin = w0 + C;
    const float *T_emb = T_lin + (size_t)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = calloc(K, sizeof(float));
    float *sum_emb_sq = calloc(K, sizeof(float));
    float *logits = calloc(C, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) logits[c] = w0[c];
        memset(sum_emb, 0, K * sizeof(float));
        memset(sum_emb_sq, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            unsigned char b = xi[j];
            const float *lin_ptr = T_lin + ((size_t)j * 256 + b) * C;
            for (int c = 0; c < C; c++) logits[c] += lin_ptr[c];

            const float *emb_ptr = T_emb + (((size_t)j * 256 + b) * K) * C;
            for (int c = 0; c < C; c++) {
                const float *e = emb_ptr + c;
                for (int kk = 0; kk < K; kk++) {
                    float val = e[kk * C];
                    sum_emb[kk] += val;
                    sum_emb_sq[kk] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float s = sum_emb[kk];
                inter += 0.5f * (s * s - sum_emb_sq[kk]);
            }
            logits[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```