```hypothesis
Family: label-fm (Factorization Machine). Adult has 8 categorical columns where pairwise interactions (e.g., education × occupation, marital-status × relationship) are known to be predictive. A degree-2 FM captures all pairwise interactions in O(f·d) time/space (f=8 factors) instead of O(d²), adding only ~57K float32 weights vs. label-linear's ~7K. With the same one-hot/z-score encoding and Adam optimizer, it should match label-gbdt's 0.866 accuracy at ~2× label-linear's inference cost. Failure mode: if interactions are negligible, the extra capacity overfits and dev accuracy drops below 0.852.
```
```python
"""Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal → z-scored (1 feature), categorical → one-hot over training values (255=unseen).
FM: score_c = bias_c + Σ_j T_lin[j,x_j,c] + ½ Σ_f ( (Σ_j T_fac[j,x_j,c,f])² - Σ_j T_fac[j,x_j,c,f]² ).
Exported as int32 magic 0x464D4C31, d, f, C; float32 T_lin[d][256][C], T_fac[d][256][C][f], bias[C]."""
import json, math, struct, sys

import numpy as np

F_DIM = 8
SEED, LR, L2_LIN, L2_FAC, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 1e-4, 64, 300000, 50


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

    # Build per-column encoding matrices E_j[256][k_j]
    enc = []
    k_list = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]  # 256 x 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float64)
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E.astype(np.float32))
        k_list.append(E.shape[1])
    k = sum(k_list)

    # Model parameters in expanded feature space
    W_lin = (rng.normal(0, math.sqrt(2.0 / k), (k, C)) * 0.01).astype(np.float32)
    V = (rng.normal(0, math.sqrt(2.0 / k), (k, C, F_DIM)) * 0.01).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [W_lin, V, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Offsets for each column in the expanded feature space
    offsets = np.cumsum([0] + k_list)[:-1]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / X.shape[0]))
    for _ in range(epochs):
        order = rng.permutation(X.shape[0])
        for s in range(0, X.shape[0], BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Build dense batch matrix Z (bsz x k)
            Z = np.empty((bsz, k), np.float32)
            for j in range(d):
                Z[:, offsets[j]:offsets[j] + k_list[j]] = enc[j][xb[:, j]]

            # Linear scores
            lin_scores = Z @ W_lin + bias  # bsz x C

            # Factorization scores
            fac_scores = np.zeros((bsz, C), np.float32)
            for f in range(F_DIM):
                V_f = V[:, :, f]  # k x C
                ZV = Z @ V_f      # bsz x C
                Z2 = Z * Z
                V2 = V_f * V_f
                ZV2 = Z2 @ V2
                fac_scores += 0.5 * (ZV * ZV - ZV2)

            scores = lin_scores + fac_scores

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_out = (probs / bsz).astype(np.float32)  # bsz x C

            # Gradients
            grad_W_lin = Z.T @ grad_out + L2_LIN * W_lin
            grad_V = np.zeros_like(V)
            for f in range(F_DIM):
                V_f = V[:, :, f]
                ZV = Z @ V_f
                # d/dV_f = Z.T @ (grad_out * ZV) - Z2.T @ (grad_out * V_f) + L2_FAC * V_f
                grad_V[:, :, f] = Z.T @ (grad_out * ZV) - (Z * Z).T @ (grad_out * V_f) + L2_FAC * V_f
            grad_bias = grad_out.sum(axis=0)
            grads = [grad_W_lin, grad_V, grad_bias]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Project to per-byte lookup tables
    T_lin = np.empty((d, 256, C), np.float32)
    T_fac = np.empty((d, 256, C, F_DIM), np.float32)
    for j in range(d):
        E = enc[j]
        off = offsets[j]
        kj = k_list[j]
        T_lin[j] = E @ W_lin[off:off + kj]
        for f in range(F_DIM):
            T_fac[j, :, :, f] = E @ V[off:off + kj, :, f]

    # Pack weights
    magic = 0x464D4C31  # "FML1"
    header = struct.pack("<4i", magic, d, F_DIM, C)
    body = T_lin.astype("<f4").tobytes() + T_fac.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax, first max wins).
 * Weights format: int32 magic=0x464D4C31, d, f, C; float32 T_lin[d][256][C], T_fac[d][256][C][f], bias[C]. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], f = hd[2], C = hd[3];
    if (C < 1 || C > 256 || f < 1 || f > 64 || d < 1 || d > 256) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    size_t expected = 16 +
        (size_t)d * 256 * C * sizeof(float) +
        (size_t)d * 256 * C * f * sizeof(float) +
        (size_t)C * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *T_fac = T_lin + (size_t)d * 256 * C;
    const float *bias = T_fac + (size_t)d * 256 * C * f;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * C * f);
    float *sum_sq = malloc(sizeof(float) * C * f);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int c = 0; c < C; c++)
            for (int kk = 0; kk < f; kk++)
                sum_v[c * f + kk] = sum_sq[c * f + kk] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_ptr = T_lin + ((size_t)j * 256 + v) * C;
            const float *fac_ptr = T_fac + ((size_t)j * 256 + v) * C * f;
            for (int c = 0; c < C; c++) {
                scores[c] += lin_ptr[c];
                for (int kk = 0; kk < f; kk++) {
                    float val = fac_ptr[c * f + kk];
                    sum_v[c * f + kk] += val;
                    sum_sq[c * f + kk] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < f; kk++) {
                float sv = sum_v[c * f + kk];
                scores[c] += 0.5f * (sv * sv - sum_sq[c * f + kk]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```