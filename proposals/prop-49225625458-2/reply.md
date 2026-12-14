```hypothesis
Factorization machines (FM) model pairwise feature interactions via low-rank embeddings, which are crucial for tabular data like Adult where feature combinations (e.g., education × occupation) strongly predict income. With k=8 embeddings per feature value, the model adds only ~230k parameters and O(d·k) inference cost (d=14), staying faster than GBDT while capturing non-linearities that linear models miss. If dev accuracy does not exceed 0.855 (label-linear +0.003), the interactions are not helping enough.
```

```python
"""Factorization Machine for tabular classification (label-fm).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Encodes each byte value as a separate categorical level (0..255).
Learns per-class linear weights and k-dim FM vectors for each (feature, value).
Exports: magic(0x464D3100), d, k, C, biases[C], linear[C][d][256], fm[C][d][256][k] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

K = 8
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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # split last 20% for tuning (not used for final training, but we fix hyperparams here)
    rng = np.random.default_rng(SEED)

    # parameters
    biases = np.zeros(C, np.float32)
    linear = np.zeros((C, d, 256), np.float32)
    fm = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)

    # Adam state
    params = [biases, linear, fm]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # forward
            # linear part: (C, B)
            lin = biases[:, None] + np.sum(linear[:, xb.T, np.arange(d)], axis=2).T  # (B, C) -> transpose later
            # FM part: efficient 0.5 * ( (sum v)^2 - sum v^2 )
            # v shape: (B, d, K) per class
            fm_sum = np.zeros((B, C, K), np.float32)
            fm_sq_sum = np.zeros((B, C, K), np.float32)
            for c in range(C):
                v_c = fm[c, xb, np.arange(d)]  # (B, d, K)
                fm_sum[:, c] = v_c.sum(axis=1)
                fm_sq_sum[:, c] = (v_c * v_c).sum(axis=1)
            inter = 0.5 * ((fm_sum * fm_sum - fm_sq_sum).sum(axis=2))  # (B, C)
            logits = lin.T + inter.T  # (C, B)
            # softmax
            logits -= logits.max(axis=0, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=0, keepdims=True)  # (C, B)
            # gradient: dL/dlogits = probs - onehot
            grad_logits = probs.copy()
            grad_logits[yb, np.arange(B)] -= 1.0
            grad_logits /= B  # (C, B)

            # backward
            # biases
            g_biases = grad_logits.sum(axis=1)  # (C,)
            # linear
            g_linear = np.zeros_like(linear)
            for c in range(C):
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(g_linear[c, j], vals, grad_logits[c])
            # fm
            g_fm = np.zeros_like(fm)
            for c in range(C):
                # grad of inter w.r.t v: v * (sum_v) - v^2? Actually d(inter)/dv_i = sum_v - v_i
                sum_v = fm_sum[:, c]  # (B, K)
                for j in range(d):
                    v_ij = fm[c, xb[:, j], j]  # (B, K)
                    grad_v = (sum_v - v_ij) * grad_logits[c][:, None]  # (B, K)
                    np.add.at(g_fm[c, j], xb[:, j], grad_v)

            # L2 regularization
            g_linear += L2 * linear
            g_fm += L2 * fm

            # Adam update
            grads = [g_biases, g_linear, g_fm]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    MAGIC = 0x464D3100
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += biases.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += fm.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference (label-fm): ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax logit). */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *biases = (const float *)(hd + 4);
    const float *linear = biases + C;
    const float *fm = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(C * sizeof(float));
    float *sum_v = malloc(C * K * sizeof(float));
    float *sum_v_sq = malloc(C * K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            logits[c] = biases[c];
            for (int j = 0; j < d; j++) {
                logits[c] += linear[((long)c * d + j) * 256 + xi[j]];
            }
        }

        memset(sum_v, 0, C * K * sizeof(float));
        memset(sum_v_sq, 0, C * K * sizeof(float));
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                const float *vec = fm + (((long)c * d + j) * 256 + v) * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = vec[kk];
                    sum_v[c * K + kk] += val;
                    sum_v_sq[c * K + kk] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float sv = sum_v[c * K + kk];
                inter += 0.5f * (sv * sv - sum_v_sq[c * K + kk]);
            }
            logits[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(sum_v_sq); free(sum_v); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```