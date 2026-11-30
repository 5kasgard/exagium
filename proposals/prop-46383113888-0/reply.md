```hypothesis
Family: label-fm (factorization machine with per-field embeddings).
Why: Adult has 14 mixed ordinal/categorical fields; pairwise interactions via low-rank embeddings capture non-linearities missed by linear models while staying far cheaper than GBDT/MLP at inference. A rank-8 FM adds only ~29k parameters and ~14*8 multiply-adds per item.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2× label-linear.
```

```python
"""label-fm: factorization machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Model: linear per-field/value weights + pairwise interactions via K-dim embeddings.
Score_c = sum_j W_lin[j, x_j, c] + 0.5 * sum_k ( (sum_j E[j, x_j, k])^2 - sum_j E[j, x_j, k]^2 ) * W_int[k, c] + b_int[c]
Exported as float32 little-endian: magic 0x464D4C31, d, K, C, then per-field tables [256][2+K], then W_int[K][C], b_int[C]."""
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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # params: W_lin[d, 256, C], E[d, 256, K], W_int[K, C], b_int[C]
    W_lin = (rng.normal(0, math.sqrt(2.0 / (256 * C)), (d, 256, C))).astype(np.float32)
    E = (rng.normal(0, math.sqrt(2.0 / (256 * K)), (d, 256, K))).astype(np.float32)
    W_int = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    b_int = np.zeros(C, np.float32)

    params = [W_lin, E, W_int, b_int]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            lin = np.zeros((bsz, C), np.float32)
            S = np.zeros((bsz, K), np.float32)
            S2 = np.zeros((bsz, K), np.float32)
            for j in range(d):
                v = xb[:, j]
                lin += W_lin[j, v]
                ejv = E[j, v]
                S += ejv
                S2 += ejv * ejv
            inter = 0.5 * (S * S - S2) @ W_int + b_int
            logits = lin + inter

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_out = (probs / bsz).astype(np.float32)  # (bsz, C)

            # gradients
            g_W_lin = np.zeros_like(W_lin)
            g_E = np.zeros_like(E)
            for j in range(d):
                v = xb[:, j]
                np.add.at(g_W_lin[j], v, grad_out)
                # d_inter/d_E = (S - E[j,v]) * W_int  -> (bsz, K)
                g_inter_E = (S - E[j, v]) @ W_int.T * grad_out.sum(axis=1, keepdims=True)  # WRONG: need per-class
                # Correct: d_score_c/d_E[j,v,k] = (S_k - E_jv_k) * W_int[k,c]
                # So for each class c, grad_E[j,v,k] += (S_k - E_jv_k) * W_int[k,c] * grad_out[:,c]
                # Vectorized:
                diff = S - E[j, v]  # (bsz, K)
                # grad_out (bsz, C), W_int (K, C) -> (bsz, K) via diff * (grad_out @ W_int.T)
                g_E[j, v] += diff * (grad_out @ W_int.T)
            g_W_int = S.T @ grad_out
            g_b_int = grad_out.sum(axis=0)

            grads = [g_W_lin, g_E, g_W_int, g_b_int]

            # Adam update with L2
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                if i < 2:  # W_lin and E get L2
                    gr += L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, K, C, then per-field [256][2+K], then W_int[K][C], b_int[C]
    field_tables = np.concatenate([W_lin, E], axis=2)  # (d, 256, 2+K)
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += field_tables.astype("<f4").tobytes()
    out += W_int.astype("<f4").tobytes()
    out += b_int.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class index.
 * Weights format: magic 0x464D4C31, int32 d, K, C; float32 field_tables[d][256][2+K], W_int[K][C], b_int[C]. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L * d * 256 * (2 + K) + 4L * K * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *field = (const float *)(hd + 4);                 // [d][256][2+K]
    const float *W_int = field + (long)d * 256 * (2 + K);         // [K][C]
    const float *b_int = W_int + (long)K * C;                     // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *lin = malloc(sizeof(float) * C);
    float *S = malloc(sizeof(float) * K);
    float *S2 = malloc(sizeof(float) * K);
    float *inter = malloc(sizeof(float) * C);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(lin, 0, C * sizeof(float));
        memset(S, 0, K * sizeof(float));
        memset(S2, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            const float *tab = field + ((long)j * 256 + xi[j]) * (2 + K);
            for (int c = 0; c < C; c++) lin[c] += tab[c];
            for (int kk = 0; kk < K; kk++) {
                float e = tab[2 + kk];
                S[kk] += e;
                S2[kk] += e * e;
            }
        }

        memset(inter, 0, C * sizeof(float));
        for (int kk = 0; kk < K; kk++) {
            float val = 0.5f * (S[kk] * S[kk] - S2[kk]);
            for (int c = 0; c < C; c++) inter[c] += val * W_int[(long)kk * C + c];
        }

        for (int c = 0; c < C; c++) scores[c] = lin[c] + inter[c] + b_int[c];

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(lin); free(S); free(S2); free(inter); free(scores);
    return 0;
}
```