```hypothesis
Family: label-fm (Factorization Machine, rank 8).  
Why: Adult has strong pairwise interactions (e.g., education×occupation, marital×sex) that a linear model misses. A rank-8 FM captures all pairwise interactions with only O(d·k) extra parameters, and the per-byte precomputation keeps inference fast (d=14, k=8, C=2).  
Failure sign: dev accuracy ≤ 0.8524 (label-linear) or instructions/item > 1500 (2× label-linear).
```

```python
"""Factorization Machine (degree 2, rank k) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Weights format: magic 0x464D3130, d, k, C; float32 w0[C], T_lin[d][256][C], T_fm[d][256][k*C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 256, 500000, 50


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

    # Build per-feature encoding matrices E_j (256 x dim_j)
    enc = []
    dims = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]          # 256 x 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float64)
            E[vals, np.arange(len(vals))] = 1.0                 # 256 x num_categories
        enc.append(E.astype(np.float32))
        dims.append(E.shape[1])

    # Offsets for concatenated encoded vector
    offs = np.cumsum([0] + dims)
    D = offs[-1]

    # FM parameters: w0[C], W[D, C], V[D, K, C]
    w0 = np.zeros(C, np.float32)
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    V = (rng.uniform(-1, 1, (D, K, C)) * math.sqrt(6.0 / (D * K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Build encoded batch Z (bsz x D)
            Z = np.empty((bsz, D), np.float32)
            for j in range(d):
                Z[:, offs[j]:offs[j+1]] = enc[j][xb[:, j]]

            # Forward
            lin = Z @ W + w0                          # bsz x C
            ZV = Z @ V.reshape(D, K * C)              # bsz x (K*C)
            ZV = ZV.reshape(bsz, K, C)                # bsz x K x C
            sum_fm = ZV.sum(axis=1)                   # bsz x C
            sum_fm_sq = (ZV * ZV).sum(axis=1)         # bsz x C
            fm = 0.5 * (sum_fm * sum_fm - sum_fm_sq)  # bsz x C
            logits = lin + fm

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad = probs / bsz                         # bsz x C

            # Gradients
            g_w0 = grad.sum(axis=0)
            g_W = Z.T @ grad + L2 * W
            g_fm = grad[:, None, :] * (sum_fm[:, :, None] - ZV)   # bsz x K x C
            g_V = np.zeros_like(V)
            for j in range(d):
                Zj = Z[:, offs[j]:offs[j+1]]          # bsz x dim_j
                g_V[offs[j]:offs[j+1]] = Zj.T @ g_fm.reshape(bsz, K * C)
            g_V += L2 * V

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            for param, g, m, v in [(w0, g_w0, m_w0, v_w0),
                                   (W, g_W, m_W, v_W),
                                   (V, g_V, m_V, v_V)]:
                m *= beta1; m += (1 - beta1) * g
                v *= beta2; v += (1 - beta2) * g * g
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Precompute per-byte contributions for inference
    T_lin = np.empty((d, 256, C), np.float32)
    T_fm = np.empty((d, 256, K * C), np.float32)
    for j in range(d):
        Ej = enc[j]                                   # 256 x dim_j
        Wj = W[offs[j]:offs[j+1]]                     # dim_j x C
        Vj = V[offs[j]:offs[j+1]].reshape(dims[j], K * C)  # dim_j x (K*C)
        T_lin[j] = Ej @ Wj
        T_fm[j] = Ej @ Vj

    # Write weights
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += T_lin.astype("<f4").tobytes()
    out += T_fm.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (rank K) for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (original features). Output: one byte class index. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)d * 256 * C + (long)d * 256 * K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *T_lin = p; p += (long)d * 256 * C;
    const float *T_fm = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lin_acc = malloc(sizeof(float) * C);
    float *fm_acc = malloc(sizeof(float) * K * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) lin_acc[c] = w0[c];
        memset(fm_acc, 0, sizeof(float) * K * C);

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *tl = T_lin + ((long)j * 256 + v) * C;
            const float *tf = T_fm + ((long)j * 256 + v) * K * C;
            for (int c = 0; c < C; c++) lin_acc[c] += tl[c];
            for (int u = 0; u < K * C; u++) fm_acc[u] += tf[u];
        }

        float best_score = -1e30f; unsigned char best = 0;
        for (int c = 0; c < C; c++) {
            float sum = 0.0f, sum_sq = 0.0f;
            for (int u = 0; u < K; u++) {
                float f = fm_acc[c * K + u];
                sum += f; sum_sq += f * f;
            }
            float score = lin_acc[c] + 0.5f * (sum * sum - sum_sq);
            if (score > best_score) { best_score = score; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```