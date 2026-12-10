```hypothesis
Family: label-fm (Factorization Machine). Adult has strong pairwise interactions (education×occupation, marital×relationship) that linear models miss. FM adds factorized interactions (k=8) with O(k·d) inference via precomputed per-column lookup tables, keeping CPU near label-linear. If dev accuracy ≤0.853 or Ir/item >1500, the approach fails.
```

```python
"""Factorization Machine for tabular label tasks: linear + factorized pairwise interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Exports per-column lookup tables: magic 0x464D3131, d, k, C; float32 w0[C], T_lin[d][256][C], T_fact[d][256][k], T_fsq[d][256][k]."""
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
    rng = np.random.default_rng(SEED)

    # Build per-column encodings (same as label-linear)
    enc = []          # list of (256, feat_dim) matrices
    col_feat_dim = [] # feature dim per column
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]  # (256, 1)
            enc.append(E)
            col_feat_dim.append(1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            col_feat_dim.append(len(vals))

    total_feat = sum(col_feat_dim)

    # Initialize FM parameters
    w0 = np.zeros(C, np.float32)
    W_lin = (rng.uniform(-1, 1, (total_feat, C)) * math.sqrt(6.0 / total_feat)).astype(np.float32)
    V = (rng.uniform(-1, 1, (total_feat, K)) * math.sqrt(6.0 / total_feat)).astype(np.float32)

    params = [w0, W_lin, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Prepare expanded feature matrix Z (n, total_feat)
    Z_list = []
    for j in range(d):
        Z_list.append(enc[j][X[:, j]])
    Z = np.concatenate(Z_list, axis=1).astype(np.float32)  # (n, total_feat)
    n = Z.shape[0]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # logits = w0 + z @ W_lin + 0.5 * sum_f((z @ V[:,f])^2 - z^2 @ V[:,f]^2)
            lin = z @ W_lin + w0  # (batch, C)
            zv = z @ V            # (batch, K)
            zv2 = (z * z) @ (V * V)  # (batch, K)
            inter = 0.5 * ((zv * zv - zv2).sum(axis=1, keepdims=True))  # (batch, 1)
            logits = lin + inter
            g = softmax_grad(logits, yy)  # (batch, C)

            # Gradients
            gw0 = g.sum(axis=0)                           # (C,)
            gWlin = z.T @ g + L2 * W_lin                   # (feat, C)
            # dL/dV = z.T @ (g * zv[:,:,None] * V[None,:,:]?) Wait, need correct grad
            # inter = 0.5 * sum_f ( (sum_i z_i V_if)^2 - sum_i z_i^2 V_if^2 )
            # d inter / d V_jf = z_j * (sum_i z_i V_if) - z_j^2 * V_jf
            # Let sum_zV = zv (batch, K)
            # For each sample: grad_V_jf = z_j * sum_zV_f - z_j^2 * V_jf
            # Vectorized: (z[:,:,None] * sum_zV[:,None,:]) - (z[:,:,None]**2 * V[None,:,:])
            # Then multiply by g (broadcast over C? No, inter is shared across classes)
            # dL/dV = z.T @ (g_sum * zv) - (z*z).T @ (g_sum * V) where g_sum = g.sum(axis=1)
            g_sum = g.sum(axis=1)  # (batch,)
            gV = z.T @ (g_sum[:, None] * zv) - (z * z).T @ (g_sum[:, None] * V) + L2 * V  # (feat, K)

            grads = [gw0, gWlin, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build per-column lookup tables for fast inference
    # T_lin[j][v][c], T_fact[j][v][f], T_fsq[j][v][f]
    T_lin = np.zeros((d, 256, C), np.float32)
    T_fact = np.zeros((d, 256, K), np.float32)
    T_fsq = np.zeros((d, 256, K), np.float32)

    feat_offset = 0
    for j in range(d):
        dim = col_feat_dim[j]
        Wj = W_lin[feat_offset:feat_offset + dim]  # (dim, C)
        Vj = V[feat_offset:feat_offset + dim]      # (dim, K)
        Ej = enc[j]                                # (256, dim)
        T_lin[j] = Ej @ Wj                         # (256, C)
        T_fact[j] = Ej @ Vj                        # (256, K)
        T_fsq[j] = (Ej * Ej) @ (Vj * Vj)           # (256, K)
        feat_offset += dim

    # Pack weights
    out = struct.pack("<4i", 0x464D3131, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += T_lin.astype("<f4").tobytes()
    out += T_fact.astype("<f4").tobytes()
    out += T_fsq.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax).
 * Weights: magic 0x464D3131, int32 d, K, C; float32 w0[C], T_lin[d][256][C], T_fact[d][256][K], T_fsq[d][256][K]. */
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
    if (nw < 16 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * C + 4L * d * 256 * (C + 2 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *T_lin = p; p += (long)d * 256 * C;
    const float *T_fact = p; p += (long)d * 256 * K;
    const float *T_fsq = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lin_acc = malloc(sizeof(float) * C);
    float *fact_acc = malloc(sizeof(float) * K);
    float *fact_sq_acc = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) lin_acc[c] = w0[c];
        for (int f = 0; f < K; f++) { fact_acc[f] = 0.0f; fact_sq_acc[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *tl = T_lin + ((long)j * 256 + v) * C;
            const float *tf = T_fact + ((long)j * 256 + v) * K;
            const float *ts = T_fsq + ((long)j * 256 + v) * K;
            for (int c = 0; c < C; c++) lin_acc[c] += tl[c];
            for (int f = 0; f < K; f++) { fact_acc[f] += tf[f]; fact_sq_acc[f] += ts[f]; }
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            float diff = fact_acc[f] * fact_acc[f] - fact_sq_acc[f];
            inter += diff;
        }
        inter *= 0.5f;

        unsigned char best = 0;
        float best_score = lin_acc[0] + inter;
        for (int c = 1; c < C; c++) {
            float sc = lin_acc[c] + inter;
            if (sc > best_score) { best_score = sc; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```