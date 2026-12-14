```hypothesis
Factorization Machine (FM) with shared low-rank embeddings captures pairwise feature interactions crucial for tabular data like Adult, where combinations of categorical features (e.g., education×occupation) are predictive. The model adds only O(d·k) parameters (d=14 features, k=8 embedding dim) over linear, keeping inference fast (~1K ops/item). Expect dev accuracy >0.855 (beating label-linear's 0.8524) at ~1.5× label-linear's instruction count. Failure: accuracy ≤0.8524 or inference cost >2× label-linear.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise dot products of per-feature embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Input bytes are used directly as indices (0..255) into per-feature embedding tables.
Exported: magic 0x464D0001, d, k, C; float32 bias[C], linear[C][d][256], embed[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
EMBED_DIM = 8
LR = 0.01
L2 = 1e-5
BATCH = 256
MAX_EPOCHS = 50
TUNE_FRAC = 0.2  # last 20% for early stopping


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

    # Split: last 20% for tuning (early stopping)
    split = int(n * (1 - TUNE_FRAC))
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)
    # Initialize: linear[C, d, 256], embed[d, 256, k], bias[C]
    linear = (rng.normal(0, 0.01, (C, d, 256)) * 0.0).astype(np.float32)  # zero init
    embed = (rng.normal(0, 0.01, (d, 256, EMBED_DIM)) * math.sqrt(2.0 / (d * EMBED_DIM))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [linear, embed, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb):
        """Return scores [B, C] for batch Xb [B, d] (uint8)"""
        B = Xb.shape[0]
        # Linear part: bias + sum_j linear[c, j, x_j]
        scores = bias.astype(np.float32)[None, :]  # [1, C]
        for j in range(d):
            scores += linear[:, j, Xb[:, j]].T  # [B, C]
        # Interaction part: sum_{j<k} dot(embed[j, x_j], embed[k, x_k])  shared across classes
        inter = np.zeros(B, np.float32)
        for j in range(d):
            ej = embed[j, Xb[:, j]]  # [B, k]
            for k2 in range(j + 1, d):
                ek = embed[k2, Xb[:, k2]]
                inter += np.sum(ej * ek, axis=1)
        scores += inter[:, None]  # broadcast to [B, C]
        return scores

    def loss_grad(scores, yb):
        """Cross-entropy gradient w.r.t scores. Returns dL/dscores [B, C]"""
        B = scores.shape[0]
        scores = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs.astype(np.float32) / B

    def sgd_step(Xb, yb, t):
        scores = forward(Xb)
        g = loss_grad(scores, yb)  # [B, C]

        # Gradients
        # bias grad
        g_bias = g.sum(axis=0)  # [C]
        # linear grad: for each j, scatter-add g[:, c] to linear[c, j, Xb[:, j]]
        g_linear = np.zeros_like(linear)
        for j in range(d):
            idx = Xb[:, j]
            for c in range(C):
                np.add.at(g_linear[c, j], idx, g[:, c])
            g_linear[:, j] += L2 * linear[:, j]
        # embed grad: for each j, g_emb[j, idx] += sum_{k!=j} embed[k, Xb[:, k]] * inter_coeff
        # where inter_coeff for pair (j,k) is g_inter summed over classes (since interaction shared)
        # g_inter = g.sum(axis=1)  [B]  because dL/dinter = sum_c dL/dscore_c
        g_inter = g.sum(axis=1)  # [B]
        g_embed = np.zeros_like(embed)
        for j in range(d):
            ej = embed[j, Xb[:, j]]  # [B, k]
            # sum over k>j
            for k2 in range(j + 1, d):
                ek = embed[k2, Xb[:, k2]]
                # d inter / d ej = ek,  d inter / d ek = ej
                coeff = g_inter[:, None]  # [B, 1]
                np.add.at(g_embed[j], Xb[:, j], coeff * ek)
                np.add.at(g_embed[k2], Xb[:, k2], coeff * ej)
        # Adam update
        grads = [g_linear, g_embed, g_bias]
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Training with early stopping on validation
    best_acc = -1.0
    best_params = None
    best_epoch = 0
    t = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            t += 1
            sgd_step(X_tr[idx], y_tr[idx], t)

        # Validation accuracy
        va_scores = forward(X_va)
        va_pred = va_scores.argmax(axis=1)
        va_acc = (va_pred == y_va).mean()

        if va_acc > best_acc:
            best_acc = va_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    # Retrain on full data for best_epoch epochs
    linear, embed, bias = [np.zeros_like(p) for p in params]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            t += 1
            sgd_step(X[idx], y[idx], t)

    # Pack weights
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D0001, d, EMBED_DIM, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (feature indices 0..255). Output: 1 byte class index.
 * Weights: magic 0x464D0001, d, k, C; float32 bias[C], linear[C][d][256], embed[d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d < 1 || d > 256 || k < 1 || k > 64 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L
        + 4L * C
        + 4L * (long)C * d * 256
        + 4L * (long)d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *ej = malloc(sizeof(float) * k);
    float *ek = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // Linear + bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            for (int c = 0; c < C; c++) scores[c] += linear[((long)c * d + j) * 256 + v];
        }

        // Pairwise interactions (shared across classes)
        float inter = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *e_j = embed + ((long)j * 256 + xi[j]) * k;
            for (int k2 = j + 1; k2 < d; k2++) {
                const float *e_k = embed + ((long)k2 * 256 + xi[k2]) * k;
                float dot = 0.0f;
                for (int z = 0; z < k; z++) dot += e_j[z] * e_k[z];
                inter += dot;
            }
        }
        for (int c = 0; c < C; c++) scores[c] += inter;

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(scores); free(ej); free(ek);
    return 0;
}
```