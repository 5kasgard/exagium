```hypothesis
Factorization Machine (FM) with latent dimension K=4 captures pairwise feature interactions
while staying extremely fast at inference (O(d*K*C) ops). Adult has 14 mixed-type features;
ordinal z-scoring and categorical one-hot are preserved from label-linear. The FM adds
a small factor matrix per (feature,value,class) so it should beat linear accuracy (0.8524)
with only ~2× the arithmetic. If dev accuracy ≤ 0.8524 or latency > 2× label-linear, the
hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D0001, d, K, C; float32 T_lin[d][256][C], T_fac[d][256][K*C], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    d = X.shape[1]
    C = card["classes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # Build expanded feature space
    exp_info = []  # per feature: (kind, data)  kind: 'ord' or 'cat'
    exp_start = []
    D = 0
    for j, t in enumerate(types):
        exp_start.append(D)
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            z = ((np.arange(256) - mu) / sd).astype(np.float32)
            exp_info.append(('ord', z))
            D += 1
        else:
            vals = np.unique(X[:, j])
            vals = vals[vals != 255]  # 255 is unseen token
            cat_map = np.full(256, len(vals), dtype=np.int32)  # default -> unseen index
            cat_map[vals] = np.arange(len(vals))
            cat_map[255] = len(vals)
            exp_info.append(('cat', cat_map))
            D += len(vals) + 1  # +1 for unseen

    # Create expanded design matrix Z (n x D)
    n = X.shape[0]
    Z = np.zeros((n, D), dtype=np.float32)
    for j in range(d):
        kind, data = exp_info[j]
        base = exp_start[j]
        xj = X[:, j]
        if kind == 'ord':
            Z[:, base] = data[xj]
        else:
            Z[np.arange(n), base + data[xj]] = 1.0

    # Initialize parameters
    W_lin = (rng.normal(0, math.sqrt(2.0 / D), (D, C))).astype(np.float32)
    V = (rng.normal(0, 0.01, (D, K, C))).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)
    params = [W_lin, V, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Zb = Z[idx]          # B x D
            yb = y[idx]          # B
            B = len(idx)

            # Forward
            linear = Zb @ W_lin + bias                # B x C
            inter = np.zeros((B, C), dtype=np.float32)
            for c in range(C):
                S = Zb @ V[:, :, c]                   # B x K
                S_sq = (Zb ** 2) @ (V[:, :, c] ** 2)  # B x K
                inter[:, c] = 0.5 * np.sum(S * S - S_sq, axis=1)
            scores = linear + inter                   # B x C

            # Softmax + cross-entropy gradient
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = (probs / B).astype(np.float32)   # B x C

            # Gradients
            grad_W_lin = Zb.T @ grad_scores               # D x C
            grad_bias = grad_scores.sum(axis=0)           # C
            grad_V = np.zeros_like(V)
            for c in range(C):
                g = grad_scores[:, c]                     # B
                S = Zb @ V[:, :, c]                       # B x K
                term1 = Zb.T @ (g[:, None] * S)           # D x K
                term2 = (Zb ** 2).T @ (g[:, None] * V[:, :, c])  # D x K
                grad_V[:, :, c] = term1 - term2

            grads = [grad_W_lin, grad_V, grad_bias]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr += L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build lookup tables for export
    T_lin = np.zeros((d, 256, C), dtype=np.float32)
    T_fac = np.zeros((d, 256, K * C), dtype=np.float32)
    for j in range(d):
        kind, data = exp_info[j]
        base = exp_start[j]
        if kind == 'ord':
            z = data
            for v in range(256):
                T_lin[j, v] = z[v] * W_lin[base]
                T_fac[j, v] = (z[v] * V[base]).reshape(K * C)
        else:
            cat_map = data
            for v in range(256):
                idx = base + cat_map[v]
                T_lin[j, v] = W_lin[idx]
                T_fac[j, v] = V[idx].reshape(K * C)

    # Write weights.bin
    magic = 0x464D0001
    header = struct.pack("<4i", magic, d, K, C)
    body = T_lin.astype("<f4").tobytes() + T_fac.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class index. */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * d * 256 * C * (1 + K) + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *T_fac = T_lin + (long)d * 256 * C;
    const float *bias = T_fac + (long)d * 256 * K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float score[256];  // C <= 256

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) score[c] = bias[c];
        float sum_f[256][64];   // C x K, K<=64
        float sum_f_sq[256][64];
        for (int c = 0; c < C; c++)
            for (int u = 0; u < K; u++)
                sum_f[c][u] = sum_f_sq[c][u] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin = T_lin + ((long)j * 256 + v) * C;
            const float *fac = T_fac + ((long)j * 256 + v) * K * C;
            for (int c = 0; c < C; c++) score[c] += lin[c];
            for (int c = 0; c < C; c++) {
                const float *fc = fac + c * K;
                for (int u = 0; u < K; u++) {
                    float f = fc[u];
                    sum_f[c][u] += f;
                    sum_f_sq[c][u] += f * f;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int u = 0; u < K; u++) {
                float sf = sum_f[c][u];
                inter += sf * sf - sum_f_sq[c][u];
            }
            score[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```