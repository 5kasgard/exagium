```hypothesis
Family: label-fm (Factorization Machine with 8 latent factors). Tabular data like Adult has strong pairwise interactions (e.g., education×occupation) that linear models miss. FM captures these with O(d·k) inference cost (k=8), adding ~5× linear's instructions but far less than MLP/GBT. If dev accuracy ≤0.855 (linear +0.003) or Ir/item >5000, the model does not justify its complexity.
```

```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via low-rank factors.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Encoding per card types: ordinal z-scored (1 dim), categorical one-hot over training values.
Exports per-byte lookup tables: int32 magic 0x464D31, d, K, C; float32 T_lin[d][256][C], b_lin[C],
V[d][256][K], W_fm[K][C], b_fm[C]. K=8 latent factors. Adam lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n))."""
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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Build per-feature encoding matrices E_j [256, dim_j]
    E_list = []
    dims = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # [256, 1]
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        E_list.append(E)
        dims.append(E.shape[1])

    # Parameters
    W_lin = [rng.uniform(-1, 1, (dims[j], C)).astype(np.float32) * math.sqrt(6.0 / dims[j]) for j in range(d)]
    V_flat = [rng.uniform(-1, 1, (dims[j], K)).astype(np.float32) * math.sqrt(6.0 / dims[j]) for j in range(d)]
    W_fm = rng.uniform(-1, 1, (K, C)).astype(np.float32) * math.sqrt(6.0 / K)
    b_lin = np.zeros(C, np.float32)
    b_fm = np.zeros(C, np.float32)

    params = W_lin + V_flat + [W_fm, b_lin, b_fm]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx_all = np.arange(n)

    for _ in range(epochs):
        rng.shuffle(idx_all)
        for s in range(0, n, BATCH):
            idx = idx_all[s:s + BATCH]
            Xb = X[idx]
            yb = y[idx]
            B = len(yb)

            # Forward
            logits_lin = np.tile(b_lin, (B, 1))
            sum_f = np.zeros((B, K), np.float32)
            sum_f2 = np.zeros((B, K), np.float32)
            v_f_list = []

            for j in range(d):
                Ej = E_list[j][Xb[:, j]]  # [B, dim_j]
                logits_lin += Ej @ W_lin[j]
                v_f = Ej @ V_flat[j]      # [B, K]
                v_f_list.append(v_f)
                sum_f += v_f
                sum_f2 += v_f * v_f

            inter = 0.5 * (sum_f * sum_f - sum_f2)  # [B, K]
            logits_fm = inter @ W_fm + b_fm
            logits = logits_lin + logits_fm

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            P = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            P[np.arange(B), yb] -= 1.0
            g = (P / B).astype(np.float32)  # [B, C]

            g_lin = g
            g_fm = g

            # Backward
            grads = []

            # W_fm, b_fm
            grads.append(inter.T @ g_fm + L2 * W_fm)
            grads.append(g_fm.sum(0))

            # d_inter = g_fm @ W_fm.T  [B, K]
            d_inter = g_fm @ W_fm.T
            # d_v_f for each feature j: d_inter * (sum_f - v_f)
            # d_W_lin_j, d_V_flat_j
            for j in range(d):
                Ej = E_list[j][Xb[:, j]]
                # linear
                grads.append(Ej.T @ g_lin + L2 * W_lin[j])
                # FM
                d_v_f = d_inter * (sum_f - v_f_list[j])
                grads.append(Ej.T @ d_v_f + L2 * V_flat[j])

            grads.append(g_lin.sum(0))  # b_lin
            grads.append(g_fm.sum(0))   # b_fm (already added? wait, b_fm is separate)
            # Actually b_fm grad is g_fm.sum(0), already in grads[1]? No, grads[1] is b_fm.
            # Order: W_fm, b_fm, then for each j: W_lin_j, V_flat_j, then b_lin, b_fm? 
            # Let's match param order: W_lin (d), V_flat (d), W_fm, b_lin, b_fm.
            # So grads should be in same order.

            # Reorder: we computed in order: W_fm, b_fm, then for j: W_lin_j, V_flat_j, then b_lin, b_fm.
            # But params order is: W_lin[0..d-1], V_flat[0..d-1], W_fm, b_lin, b_fm.
            # So we need to collect grads in that order.

            # Let's recompute grads in param order.
            grads_ordered = []
            # W_lin
            for j in range(d):
                Ej = E_list[j][Xb[:, j]]
                grads_ordered.append(Ej.T @ g_lin + L2 * W_lin[j])
            # V_flat
            for j in range(d):
                Ej = E_list[j][Xb[:, j]]
                d_v_f = d_inter * (sum_f - v_f_list[j])
                grads_ordered.append(Ej.T @ d_v_f + L2 * V_flat[j])
            # W_fm
            grads_ordered.append(inter.T @ g_fm + L2 * W_fm)
            # b_lin
            grads_ordered.append(g_lin.sum(0))
            # b_fm
            grads_ordered.append(g_fm.sum(0))

            # Adam update
            t = 0
            for i, (p, gr) in enumerate(zip(params, grads_ordered)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                t += 1
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export lookup tables
    T_lin = np.stack([E_list[j] @ W_lin[j] for j in range(d)], axis=0).astype(np.float32)  # [d, 256, C]
    V_tab = np.stack([E_list[j] @ V_flat[j] for j in range(d)], axis=0).astype(np.float32)  # [d, 256, K]

    out = struct.pack("<4i", 0x464D31, d, K, C)
    out += T_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    out += V_tab.astype("<f4").tobytes()
    out += W_fm.astype("<f4").tobytes()
    out += b_fm.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || d < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)d * 256 * K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *b_lin = T_lin + (long)d * 256 * C;
    const float *V = b_lin + C;
    const float *W_fm = V + (long)d * 256 * K;
    const float *b_fm = W_fm + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc_lin = malloc(sizeof(float) * C);
    float *acc_fm = malloc(sizeof(float) * C);
    float *sum_f = malloc(sizeof(float) * K);
    float *sum_f2 = malloc(sizeof(float) * K);
    float *inter = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) acc_lin[c] = b_lin[c];
        for (int l = 0; l < K; l++) { sum_f[l] = 0.0f; sum_f2[l] = 0.0f; }

        for (int j = 0; j < d; j++) {
            const float *t = T_lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc_lin[c] += t[c];
            const float *v = V + ((long)j * 256 + xi[j]) * K;
            for (int l = 0; l < K; l++) {
                float vl = v[l];
                sum_f[l] += vl;
                sum_f2[l] += vl * vl;
            }
        }

        for (int l = 0; l < K; l++)
            inter[l] = 0.5f * (sum_f[l] * sum_f[l] - sum_f2[l]);

        for (int c = 0; c < C; c++) acc_fm[c] = b_fm[c];
        for (int l = 0; l < K; l++)
            for (int c = 0; c < C; c++)
                acc_fm[c] += inter[l] * W_fm[(long)l * C + c];

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (acc_lin[c] + acc_fm[c] > acc_lin[best] + acc_fm[best])
                best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```