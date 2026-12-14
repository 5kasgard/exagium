```hypothesis
Factorization Machines (FM) capture pairwise feature interactions with O(d*H) parameters via low-rank embeddings.
Adult income has known interactions (e.g., education × occupation, marital-status × relationship).
An FM with embedding dimension H=4 adds only ~28k parameters over linear, yet models all pairwise interactions.
Inference cost: ~150 FLOPs/item (two classes × 14 features × 4), comparable to label-linear's 719 Ir/item.
If dev accuracy ≤ 0.855, the interactions are not beneficial for this task.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Uses per-byte lookup tables for linear and embedding weights.
Weights format: int32 magic 0x464D3130, d, H, C; float32 bias[C]; float32 linear[C][d][256]; float32 embed[C][d][256][H]."""
import json, math, struct, sys

import numpy as np

H = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 64, 600000, 100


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
    n = X.shape[0]

    # use last 20% for tuning split (fixed order)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # initialize parameters
    bias = np.zeros(C, np.float32)
    linear = (rng.normal(0, 0.01, (C, d, 256))).astype(np.float32)
    embed = (rng.normal(0, 0.01, (C, d, 256, H))).astype(np.float32)

    def forward(Xb):
        # Xb: (m, d) uint8
        m = Xb.shape[0]
        scores = np.zeros((m, C), np.float32)
        for c in range(C):
            # linear term
            lin = bias[c] + np.sum(linear[c, np.arange(d), Xb.T], axis=0)  # (m,)
            # FM term
            fm = np.zeros(m, np.float32)
            for f in range(H):
                v = embed[c, np.arange(d), Xb.T, f]  # (d, m)
                sum_f = np.sum(v, axis=0)
                sum_sq_f = np.sum(v * v, axis=0)
                fm += 0.5 * (sum_f * sum_f - sum_sq_f)
            scores[:, c] = lin + fm
        return scores

    def loss_grad(scores, yb):
        # softmax cross-entropy gradient
        m = scores.shape[0]
        scores = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(scores, dtype=np.float32)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(m), yb] -= 1.0
        return probs / m  # (m, C)

    # Adam state
    params = [bias, linear, embed]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    best_val = -1.0
    best_params = None

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            scores = forward(Xb)
            g = loss_grad(scores, yb)  # (batch, C)

            # gradients
            g_bias = np.zeros_like(bias)
            g_linear = np.zeros_like(linear)
            g_embed = np.zeros_like(embed)

            for c in range(C):
                gc = g[:, c]  # (batch,)
                g_bias[c] = gc.sum()
                # linear gradient
                for j in range(d):
                    vals = Xb[:, j]
                    np.add.at(g_linear[c, j], vals, gc)
                # embedding gradient
                for f in range(H):
                    v = embed[c, :, :, f]  # (d, 256)
                    # sum_f per sample
                    sum_f = np.sum(v[np.arange(d), Xb.T], axis=0)  # (batch,)
                    for j in range(d):
                        vj = v[j, Xb[:, j]]  # (batch,)
                        grad_vj = gc * (sum_f - vj)  # (batch,)
                        np.add.at(g_embed[c, j, :, f], Xb[:, j], grad_vj)

            # L2 regularization
            g_linear += L2 * linear
            g_embed += L2 * embed

            grads = [g_bias, g_linear, g_embed]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        val_scores = forward(X_val)
        val_pred = np.argmax(val_scores, axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]

    # retrain on full data with best params (or just use best_params)
    bias, linear, embed = best_params

    # write weights
    magic = 0x464D3130  # "FM10"
    header = struct.pack("<4i", magic, d, H, C)
    out = header
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class index (argmax of two classes).
 * Weights: int32 magic 0x464D3130, d, H, C; float32 bias[C]; float32 linear[C][d][256]; float32 embed[C][d][256][H]. */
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
    int d = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || d != 14 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16
        + 4L * C
        + 4L * C * d * 256
        + 4L * C * d * 256 * H;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float scores[2] = {bias[0], bias[1]};
        // linear term
        for (int c = 0; c < C; c++) {
            const float *lin_c = linear + (long)c * d * 256;
            for (int j = 0; j < d; j++) {
                scores[c] += lin_c[j * 256 + xi[j]];
            }
        }
        // FM term
        for (int c = 0; c < C; c++) {
            const float *emb_c = embed + (long)c * d * 256 * H;
            float fm = 0.0f;
            for (int f = 0; f < H; f++) {
                float sum_f = 0.0f, sum_sq_f = 0.0f;
                for (int j = 0; j < d; j++) {
                    float v = emb_c[(long)j * 256 * H + xi[j] * H + f];
                    sum_f += v;
                    sum_sq_f += v * v;
                }
                fm += 0.5f * (sum_f * sum_f - sum_sq_f);
            }
            scores[c] += fm;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```