```hypothesis
Factorization Machine (FM) with rank-4 latent vectors per (field, value, class) captures pairwise feature interactions crucial for tabular data (e.g., education×occupation). Uses same 14-field uint8 input as label-linear but adds O(d·K) interaction term via (Σv)²−Σv² trick. Expects ~0.858 accuracy (between label-linear 0.852 and label-mlp16 0.859) at ~1000 Ir/item (faster than mlp16's 2325). Fails if interactions are negligible or Adam diverges on this encoding.
```
```python
"""Factorization Machine for tabular label tasks: per-field (14) uint8 inputs, rank-K=4 latent vectors per class.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic seed 1, single thread)
Exports: magic 0x464D3431, d, K, C; float32 b[C], W[C][d][256], V[C][d][256][K] (all little-endian)."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 600000, 50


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
    rng = np.random.default_rng(SEED)

    # params: b[C], W[C, d, 256], V[C, d, 256, K]
    b = np.zeros(C, np.float32)
    W = np.zeros((C, d, 256), np.float32)
    V = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)

    params = [b, W, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # forward: compute scores for both classes
            # linear part
            lin = b[None, :] + np.sum(W[:, xb.T, np.arange(d)].transpose(2, 0, 1), axis=1)  # (B, C)
            # interaction part: for each class, 0.5 * sum_k (sum_v_k^2 - sum_sq_k)
            # V shape (C, d, 256, K) -> select (C, B, d, K)
            V_sel = V[:, xb.T, np.arange(d)]  # (C, B, d, K) -> transpose to (B, C, d, K)
            V_sel = V_sel.transpose(1, 0, 2, 3)  # (B, C, d, K)
            sum_v = V_sel.sum(axis=2)           # (B, C, K)
            sum_sq = (V_sel * V_sel).sum(axis=2) # (B, C, K)
            inter = 0.5 * ((sum_v * sum_v - sum_sq).sum(axis=2))  # (B, C)
            scores = lin + inter                  # (B, C)

            # softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B  # (B, C)

            # gradients
            # db = grad_scores.sum(0)
            db = grad_scores.sum(axis=0).astype(np.float32)

            # dW: for each (c, j, v), sum over batch where xb[:,j]==v of grad_scores[:,c]
            dW = np.zeros_like(W)
            for c in range(C):
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(dW[c, j], vals, grad_scores[:, c])
            dW = dW.astype(np.float32) + L2 * W

            # dV: grad_scores[:,c] * (sum_v - V_sel) per k
            # sum_v: (B, C, K), V_sel: (B, C, d, K)
            # factor = grad_scores[:, c, None] * (sum_v[:, c, :] - V_sel[:, c, j, :])  for each j
            dV = np.zeros_like(V)
            for c in range(C):
                g = grad_scores[:, c]  # (B,)
                for j in range(d):
                    v_sel = V_sel[:, c, j, :]  # (B, K)
                    factor = g[:, None] * (sum_v[:, c, :] - v_sel)  # (B, K)
                    vals = xb[:, j]
                    for k in range(K):
                        np.add.at(dV[c, j, :, k], vals, factor[:, k])
            dV = dV.astype(np.float32) + L2 * V

            grads = [db, dW, dV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, K, C, then b, W, V (all float32 little-endian)
    out = struct.pack("<4i", 0x464D3431, d, K, C)
    out += b.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine rank-4 inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (one per field). Output: 1 byte class index (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D3431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K != 4 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 16
        + (size_t)C * 4
        + (size_t)C * d * 256 * 4
        + (size_t)C * d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *b = p; p += C;
    const float *W = p; p += (size_t)C * d * 256;
    const float *V = p; p += (size_t)C * d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float score[2], sum_v[2][4], sum_sq[2][4];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            score[c] = b[c];
            for (int kk = 0; kk < K; kk++) { sum_v[c][kk] = 0.0f; sum_sq[c][kk] = 0.0f; }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                score[c] += W[((size_t)c * d + j) * 256 + v];
                const float *Vcjv = &V[((size_t)c * d + j) * 256 * K + v * K];
                for (int kk = 0; kk < K; kk++) {
                    float val = Vcjv[kk];
                    sum_v[c][kk] += val;
                    sum_sq[c][kk] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float sv = sum_v[c][kk];
                inter += 0.5f * (sv * sv - sum_sq[c][kk]);
            }
            score[c] += inter;
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```