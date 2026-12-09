```hypothesis
Factorization Machine (label-fm) captures pairwise feature interactions via low-rank embeddings, crucial for Adult where combinations like education×occupation and capital-gain×hours-per-week are predictive. With rank k=8-16, it adds only O(k·D) params vs linear, and inference is O(k·d) per item (d=14 active features) — far cheaper than GBDT/MLP. If dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 2325 (label-mlp16), the approach fails.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via rank-k embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Encoding: ordinal z-scored (1 dim each), categorical one-hot over training values. FM: score_c = b_c + Σ_i W_{c,i} x_i + ½ Σ_f [(Σ_i V_{i,f} x_i)² - Σ_i V_{i,f}² x_i²].
Hyperparameters chosen on last 20% of train (tuning split), then retrained on all train. Adam lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K_CHOICES = [4, 8, 12, 16]  # rank candidates


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_enc(card, X):
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def flatten(X, enc):
    """Return (Z, active_indices_per_row) where Z is concatenated one-hot/ordinal, and active_idx lists the column index in Z for each original feature."""
    n, d = X.shape
    parts = []
    active = np.zeros((n, d), dtype=np.int32)
    offset = 0
    for j, E in enumerate(enc):
        cols = E.shape[1]
        if cols == 1:  # ordinal
            parts.append(E[X[:, j]].reshape(n, 1))
            active[:, j] = offset
        else:  # categorical one-hot
            parts.append(E[X[:, j]])
            # for each row, find which column is 1
            rows = np.arange(n)
            cats = X[rows, j]
            active[rows, j] = offset + cats
        offset += cols
    Z = np.concatenate(parts, axis=1).astype(np.float32)
    return Z, active, offset


def fm_forward(Z, active, W, V, b, k, C):
    """Z: (n, D) dense (but we only use active), active: (n, d) indices, W: (C, D), V: (D, k), b: (C,). Returns logits (n, C)."""
    n, d = active.shape
    # Linear term: (n, C) = b + Z_active @ W.T  -- but Z_active is 1.0 at active positions
    # Since Z is one-hot/ordinal (value 1.0 for active), linear = b + sum_{j} W[:, active[:,j]]
    lin = b.reshape(1, C) + np.sum(W[:, active], axis=1)  # (n, C) via broadcasting
    # FM term (shared across classes): 0.5 * sum_f [ (sum_i V_{i,f})^2 - sum_i V_{i,f}^2 ]
    # For each row, active indices give the V vectors
    V_active = V[active]  # (n, d, k)
    sum_V = V_active.sum(axis=1)  # (n, k)
    sum_V2 = (V_active ** 2).sum(axis=1)  # (n, k)
    fm = 0.5 * ((sum_V ** 2) - sum_V2).sum(axis=1, keepdims=True)  # (n, 1)
    return lin + fm


def train_fm(Z, y, active, D, k, C, rng, n_epochs):
    W = (rng.uniform(-1, 1, (C, D)) * math.sqrt(6.0 / D)).astype(np.float32)
    V = (rng.uniform(-1, 1, (D, k)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, V, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = Z.shape[0]
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, act = Z[idx], y[idx], active[idx]
            logits = fm_forward(z, act, W, V, b, k, C)
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # (B, C)
            # Gradients
            # Linear: W_c += sum_b grad_logits_{b,c} * x_b  (x_b is 1 at active)
            # For each class c, for each feature j, W[c, active[b,j]] += grad_logits[b,c]
            gW = np.zeros_like(W)
            for c in range(C):
                np.add.at(gW[c], act.ravel(), grad_logits[:, c].repeat(act.shape[1]))
            gW += L2 * W
            # Bias
            gb = grad_logits.sum(axis=0)  # (C,)
            # FM: fm = 0.5 * sum_f [ (sum_i V_{i,f})^2 - sum_i V_{i,f}^2 ]
            # d_fm/dV_{i,f} = (sum_i V_{i,f}) - V_{i,f} = sum_{j!=i} V_{j,f}
            # For each active index i in example b, grad_V[i,f] += sum_c grad_logits_{b,c} * (sum_V_{b,f} - V_{i,f})
            # Since grad_logits sums over classes, let g_fm = grad_logits.sum(axis=1) (B,)
            g_fm = grad_logits.sum(axis=1)  # (B,)
            V_active = V[act]  # (B, d, k)
            sum_V = V_active.sum(axis=1)  # (B, k)
            # g_V[b, j, f] = g_fm[b] * (sum_V[b,f] - V_active[b,j,f])
            gV_active = g_fm[:, None, None] * (sum_V[:, None, :] - V_active)  # (B, d, k)
            gV = np.zeros_like(V)
            np.add.at(gV, act.ravel(), gV_active.reshape(-1, k))
            gV += L2 * V
            grads = [gW, gV, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, V, b


def eval_acc(Z, y, active, W, V, b, k, C):
    logits = fm_forward(Z, active, W, V, b, k, C)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    enc = build_enc(card, X)
    Z, active, D = flatten(X, enc)
    n = Z.shape[0]

    # Tuning split: last 20%
    split = int(n * 0.8)
    Z_tr, Z_va = Z[:split], Z[split:]
    y_tr, y_va = y[:split], y[split:]
    act_tr, act_va = active[:split], active[split:]

    best_k, best_acc = K_CHOICES[0], -1
    for k in K_CHOICES:
        n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(Z_tr)))
        W, V, b = train_fm(Z_tr, y_tr, act_tr, D, k, C, rng, n_epochs)
        acc = eval_acc(Z_va, y_va, act_va, W, V, b, k, C)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # Retrain on all data with best k
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W, V, b = train_fm(Z, y, active, D, best_k, C, rng, n_epochs)

    # Pack weights: magic, d, k, C, D; then b[C], W[C][D], V[D][k] (all float32 little-endian)
    magic = 0x464D3100  # 'FM1\0'
    out = struct.pack("<5i", magic, d, best_k, C, D)
    out += b.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for tabular label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (14 for Adult). Output: 1 byte class index (argmax, first max wins).
 * Weights format (little-endian):
 *   int32 magic=0x464D3100, d, k, C, D
 *   float32 b[C]
 *   float32 W[C][D]  (row-major)
 *   float32 V[D][k]  (row-major)
 * Score_c = b_c + sum_{j=1..d} W_{c, active_j} + 0.5 * sum_f [ (sum_j V_{active_j,f})^2 - sum_j V_{active_j,f}^2 ] */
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
    if (nw < 20 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3], D = hd[4];
    if (C < 1 || C > 256 || k < 1 || k > 64 || d < 1 || d > 256 || D < d) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (C + (long)C * D + (long)D * k);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *b = (const float *)(hd + 5);
    const float *W = b + C;
    const float *V = W + (long)C * D;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sumV = (float *)malloc(sizeof(float) * k);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // Linear term: b_c + sum_j W_{c, active_j}
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            int idx = xi[j];  // active index in flattened space
            if (idx < 0 || idx >= D) { fprintf(stderr, "active index %d out of range [0,%d)\n", idx, D); return 3; }
            const float *Wrow = W + (long)idx;  // W is C x D, but stored row-major: W[c][idx] at W[c*D + idx]
            // Actually W is C rows, D cols: W[c*D + idx]
            for (int c = 0; c < C; c++) scores[c] += W[(long)c * D + idx];
        }

        // FM term: 0.5 * sum_f [ (sum_j V_{active_j,f})^2 - sum_j V_{active_j,f}^2 ]
        memset(sumV, 0, sizeof(float) * k);
        for (int j = 0; j < d; j++) {
            int idx = xi[j];
            const float *Vrow = V + (long)idx * k;
            for (int f = 0; f < k; f++) sumV[f] += Vrow[f];
        }
        float fm = 0.0f;
        for (int j = 0; j < d; j++) {
            int idx = xi[j];
            const float *Vrow = V + (long)idx * k;
            for (int f = 0; f < k; f++) {
                float v = Vrow[f];
                fm += sumV[f] * v - v * v;
            }
        }
        fm *= 0.5f;
        for (int c = 0; c < C; c++) scores[c] += fm;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```