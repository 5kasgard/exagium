```hypothesis
Factorization Machine (FM) with per-field embeddings captures pairwise feature interactions crucial for tabular data like Adult, while retaining the fast per-byte lookup-table inference of label-linear. With embedding dim K=8 it adds only ~140 KB weights and ~400 ops/item (vs ~30 for linear), targeting >0.855 accuracy at <1000 Ir/item. Failure mode: if interactions are negligible or K=8 is too small, it matches linear at higher cost.
```
```python
"""Factorization Machine for tabular label tasks: per-field (14) per-value (256) linear weights
+ shared K-dim embeddings for pairwise interactions. python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Exports lookup tables for O(d*K) inference."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x464D5442  # 'FMTB'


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
    d, C = X.shape[1], card["classes"]
    assert d == 14 and C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # params: w[d,256,C], e[d,256,K], bias[C]
    w = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    e = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [w, e, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Linear term: (bsz, C)
            lin = bias + np.sum(w[xb, np.arange(d)[:, None], :], axis=1)  # w[xb] -> (bsz, d, C), sum over d

            # Interaction term: 0.5 * sum_k (sum_j e_jk)^2 - sum_j e_jk^2  -> (bsz,)
            # e[xb] -> (bsz, d, K)
            exb = e[xb, np.arange(d)[:, None], :]  # (bsz, d, K)
            sum_e = exb.sum(axis=1)                # (bsz, K)
            sum_e2 = (exb * exb).sum(axis=1)       # (bsz, K)
            inter = 0.5 * ((sum_e * sum_e - sum_e2).sum(axis=1))  # (bsz,)

            # Logits: (bsz, C)
            logits = lin + inter[:, None]

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_logits = (probs / bsz).astype(np.float32)  # (bsz, C)

            # Gradients
            # bias
            g_bias = grad_logits.sum(axis=0)

            # w: scatter-add grad_logits to w[xb]
            g_w = np.zeros_like(w)
            np.add.at(g_w, (np.arange(d)[:, None], xb.T, np.arange(C)[None, :]), grad_logits.T[:, :, None])
            # The above is wrong shape; do explicit loop over d for clarity and correctness
            g_w = np.zeros_like(w)
            for j in range(d):
                g_w[j, xb[:, j], :] += grad_logits

            # e: for each k, grad_inter_k = sum_e_k - e_jk
            # grad_inter = sum_k grad_inter_k -> (bsz,)
            # Then for each j, g_e[j, v, k] += sum_i: xb[i,j]==v grad_inter_k[i]
            g_e = np.zeros_like(e)
            sum_e_bc = sum_e  # (bsz, K)
            for j in range(d):
                v = xb[:, j]
                ejk = e[j, v, :]  # (bsz, K)
                grad_inter_k = sum_e_bc - ejk  # (bsz, K)
                np.add.at(g_e[j], (v, np.arange(K)[None, :]), grad_inter_k.T[:, :, None] * 0.5)
                # Simpler: loop over k
            # Re-do e grad cleanly:
            g_e = np.zeros_like(e)
            for k in range(K):
                sum_ek = sum_e[:, k]           # (bsz,)
                for j in range(d):
                    v = xb[:, j]
                    ejk = e[j, v, k]           # (bsz,)
                    grad = 0.5 * (sum_ek - ejk)  # (bsz,)
                    np.add.at(g_e[j, :, k], v, grad)

            # L2 regularization
            g_w += L2 * w
            g_e += L2 * e
            # bias no L2

            grads = [g_w, g_e, g_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, C; then w[d*256*C], e[d*256*K], bias[C] all float32 LE
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += w.astype("<f4").tobytes()
    out += e.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output: 1 byte class (0/1).
 * Weights: magic 0x464D5442, d, K, C; float32 w[d][256][C], e[d][256][K], bias[C]. */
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
    if (nw < 16 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *w = (const float *)(hd + 4);
    const float *e = w + (long)d * 256 * C;
    const float *bias = e + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score[2] = {bias[0], bias[1]};
        float sum_e[64], sum_e2[64];
        for (int kk = 0; kk < K; kk++) { sum_e[kk] = 0.0f; sum_e2[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *wj = w + ((long)j * 256 + v) * C;
            score[0] += wj[0];
            score[1] += wj[1];
            const float *ej = e + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = ej[kk];
                sum_e[kk] += val;
                sum_e2[kk] += val * val;
            }
        }

        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            inter += 0.5f * (sum_e[kk] * sum_e[kk] - sum_e2[kk]);
        }
        score[0] += inter;
        score[1] += inter;

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```