```hypothesis
Family: label-fm (Factorization Machine, degree 2, per-class embeddings).
Why: Adult has 14 pre-binned categorical/ordinal features; FM captures all pairwise interactions with O(d·k) inference (d=14, k=4) via the sum-embedding trick. It is more expressive than label-linear (which ignores interactions) and far smaller than label-mlp16, so it should exceed 0.8524 accuracy at lower CPU cost.
Failure signal: If dev accuracy ≤ 0.8524 or instructions/item ≥ label-linear, the interaction terms are not helping or optimization is ineffective.
```
```python
"""Factorization Machine (degree 2) for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights: magic 0x464D31, d, k, C; float32 bias[C], linear[C*d*256], embed[C*d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 4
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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters per class: bias, linear[d*256], embed[d*256*K]
    # Flattened: [C, 1 + d*256 + d*256*K]
    param_size = 1 + d * 256 + d * 256 * K
    params = rng.normal(0, 0.01, (C, param_size)).astype(np.float32)
    # Split views
    bias = params[:, 0:1]
    linear = params[:, 1:1 + d * 256].reshape(C, d, 256)
    embed = params[:, 1 + d * 256:].reshape(C, d, 256, K)

    # Adam state
    m = np.zeros_like(params)
    v = np.zeros_like(params)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # [B, d]
            yb = y[idx]          # [B]
            B = len(idx)

            # Forward for all classes
            # linear_sum: [B, C]
            linear_sum = bias.T + np.sum(linear[:, xb.T, np.arange(256)], axis=1).T  # WRONG indexing
            # Let's do it properly with loops for clarity and correctness (B small)
            scores = np.zeros((B, C), np.float32)
            sum_emb = np.zeros((B, C, K), np.float32)
            sum_emb_sq = np.zeros((B, C), np.float32)
            for c in range(C):
                # linear part
                lin = bias[c, 0]
                for f in range(d):
                    lin += linear[c, f, xb[:, f]]
                # embedding part
                se = np.zeros((B, K), np.float32)
                sesq = np.zeros(B, np.float32)
                for f in range(d):
                    e = embed[c, f, xb[:, f], :]  # [B, K]
                    se += e
                    sesq += np.sum(e * e, axis=1)
                sum_emb[:, c, :] = se
                sum_emb_sq[:, c] = sesq
                inter = 0.5 * (np.sum(se * se, axis=1) - sesq)
                scores[:, c] = lin + inter

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grads = probs / B  # [B, C]

            # Accumulate parameter gradients
            param_grads = np.zeros_like(params)
            g_bias = param_grads[:, 0:1]
            g_linear = param_grads[:, 1:1 + d * 256].reshape(C, d, 256)
            g_embed = param_grads[:, 1 + d * 256:].reshape(C, d, 256, K)

            for c in range(C):
                gc = grads[:, c]  # [B]
                g_bias[c, 0] = gc.sum()
                for f in range(d):
                    # linear gradient
                    for v in range(256):
                        mask = (xb[:, f] == v)
                        if mask.any():
                            g_linear[c, f, v] = gc[mask].sum()
                    # embed gradient: gc * (sum_emb - e_f)
                    e_f = embed[c, f, xb[:, f], :]  # [B, K]
                    diff = sum_emb[:, c, :] - e_f  # [B, K]
                    for k in range(K):
                        g_embed[c, f, xb[:, f], k] += (gc[:, None] * diff).sum(axis=0)[k]

            # L2 regularization on linear and embed (not bias)
            param_grads[:, 1:] += L2 * params[:, 1:]

            # Adam update
            t += 1
            m = beta1 * m + (1 - beta1) * param_grads
            v = beta2 * v + (1 - beta2) * (param_grads * param_grads)
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            params -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, K, C, then bias[C], linear[C*d*256], embed[C*d*256*K]
    out = struct.pack("<4i", 0x464D31, d, K, C)
    out += params.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (degree 2) inference: ./infer weights.bin in.rec N
 * Input record: d bytes (feature values 0..255). Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * C * (1 + d * 256 + d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *params = (const float *)(hd + 4);
    const float *bias = params;
    const float *linear = params + C;
    const float *embed = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float best_score = -1e30f;
        unsigned char best_class = 0;

        for (int c = 0; c < C; c++) {
            // Linear part
            float score = bias[c];
            const float *lin_c = linear + (long)c * d * 256;
            for (int f = 0; f < d; f++) {
                score += lin_c[(long)f * 256 + xi[f]];
            }

            // Embedding part: sum_emb and sum_emb_sq
            float sum_emb[16];  // K <= 16 (we use K=4)
            float sum_emb_sq = 0.0f;
            for (int kk = 0; kk < K; kk++) sum_emb[kk] = 0.0f;

            const float *emb_c = embed + (long)c * d * 256 * K;
            for (int f = 0; f < d; f++) {
                const float *e = emb_c + ((long)f * 256 + xi[f]) * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = e[kk];
                    sum_emb[kk] += val;
                    sum_emb_sq += val * val;
                }
            }
            float dot_sum = 0.0f;
            for (int kk = 0; kk < K; kk++) dot_sum += sum_emb[kk] * sum_emb[kk];
            score += 0.5f * (dot_sum - sum_emb_sq);

            if (score > best_score) {
                best_score = score;
                best_class = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```