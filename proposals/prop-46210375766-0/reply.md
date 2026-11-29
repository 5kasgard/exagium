```hypothesis
Family: label-fm (Factorization Machine). The Adult dataset has strong pairwise interactions (e.g., education×occupation, marital-status×relationship) that linear models miss. A field-aware FM with k=4 embeddings per field captures all 91 field-pair interactions in O(d·k) time, adding only ~15KB weights. It should beat label-linear's 0.8524 accuracy while staying near its 719 Ir/item cost. Failure: if dev accuracy ≤0.8524 or Ir/item >1500.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Encodes ordinal as z-scored float, categorical as category index (255=unseen).
FM: score = w0 + Σ_j linear_j[x_j] + 0.5*(||Σ_j emb_j[x_j]||^2 - Σ_j ||emb_j[x_j]||^2).
Trained with Adam on logistic loss, L2 on all params. Exports per-byte lookup tables.
Weights format: magic=0x464D0001, d, k, C; float32 linear[d][256]; float32 emb[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 4  # embedding dimension


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Split tuning (last 20%) for hyperparameter selection if needed
    tune_start = int(n * 0.8)
    # For now, fixed hyperparameters; could select K, LR, L2 here

    # Build encoding info per field
    field_info = []
    for j, t in enumerate(types):
        col = X_bytes[:, j]
        if t == "ordinal":
            # z-score on training values (0-254), 255 treated as 0
            vals = col[col < 255].astype(np.float64)
            mu = vals.mean() if len(vals) else 0.0
            sd = vals.std() if len(vals) > 1 else 1.0
            z = np.zeros(256, np.float32)
            z[:255] = ((np.arange(255, dtype=np.float32) - mu) / sd)
            field_info.append(("ordinal", z, None))
        else:
            # categorical: map training values to 0..n_cat-1, 255=unseen
            cats = np.unique(col[col < 255])
            cat_to_idx = {c: i for i, c in enumerate(cats)}
            n_cat = len(cats)
            field_info.append(("categorical", cat_to_idx, n_cat))

    # Initialize parameters
    # linear[d][256], emb[d][256][K]
    linear = np.zeros((d, 256), np.float32)
    emb = np.zeros((d, 256, K), np.float32)

    # Xavier init for embeddings
    scale = math.sqrt(6.0 / (1 + K))
    for j in range(d):
        t, info, n_cat = field_info[j]
        if t == "ordinal":
            z = info
            w_lin = rng.uniform(-0.01, 0.01).astype(np.float32)
            v_emb = (rng.uniform(-1, 1, K) * scale).astype(np.float32)
            for v in range(256):
                zv = z[v]
                linear[j, v] = w_lin * zv
                emb[j, v] = v_emb * zv
        else:
            cat_to_idx = info
            # init per-category
            w_lin = (rng.uniform(-0.01, 0.01, n_cat)).astype(np.float32)
            v_emb = (rng.uniform(-1, 1, (n_cat, K)) * scale).astype(np.float32)
            for v in range(255):
                if v in cat_to_idx:
                    idx = cat_to_idx[v]
                    linear[j, v] = w_lin[idx]
                    emb[j, v] = v_emb[idx]
            # unseen (255) init to zero (or average)
            linear[j, 255] = 0.0
            emb[j, 255] = 0.0

    # Precompute design matrices for training: for each sample, the linear and emb contributions
    # But we can compute on the fly per batch for memory efficiency
    # Instead, precompute linear_part[n, d] and emb_part[n, d, K]? Too big.
    # Compute per batch from X_bytes using field_info.

    def get_batch_feats(idx):
        """Return linear_batch[B, d], emb_batch[B, d, K] for indices idx."""
        B = len(idx)
        lin_batch = np.zeros((B, d), np.float32)
        emb_batch = np.zeros((B, d, K), np.float32)
        for j in range(d):
            t, info, n_cat = field_info[j]
            vals = X_bytes[idx, j]
            if t == "ordinal":
                z = info
                lin_batch[:, j] = z[vals]
                for u in range(K):
                    emb_batch[:, j, u] = z[vals] * emb[j, 0, u]  # emb[j, v, u] = z[v] * v_emb[u]
            else:
                cat_to_idx = info
                for b, v in enumerate(vals):
                    if v in cat_to_idx:
                        lin_batch[b, j] = linear[j, v]
                        emb_batch[b, j] = emb[j, v]
                    else:
                        lin_batch[b, j] = linear[j, 255]
                        emb_batch[b, j] = emb[j, 255]
        return lin_batch, emb_batch

    # Adam state
    params = [linear.ravel(), emb.ravel()]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sigmoid(x):
        x = np.clip(x, -20, 20)
        return 1.0 / (1.0 + np.exp(-x))

    def compute_loss_and_grad(lin_batch, emb_batch, y_batch):
        """Returns loss, grad_linear[d,256], grad_emb[d,256,K]"""
        B = lin_batch.shape[0]
        # FM score per sample
        linear_sum = lin_batch.sum(axis=1)  # [B]
        emb_sum = emb_batch.sum(axis=1)     # [B, K]
        emb_sq_sum = (emb_batch ** 2).sum(axis=(1, 2))  # [B]
        emb_sum_sq = (emb_sum ** 2).sum(axis=1)         # [B]
        interaction = 0.5 * (emb_sum_sq - emb_sq_sum)   # [B]
        scores = linear_sum + interaction                # [B]
        probs = sigmoid(scores)
        # Logistic loss gradient wrt scores
        d_scores = (probs - y_batch).astype(np.float32)  # [B]
        # Gradient wrt linear part: d_scores * 1
        # Gradient wrt emb part: d_scores * (emb_sum - emb_batch)  [B, d, K]
        # But we need to accumulate per (field, value)
        grad_linear = np.zeros((d, 256), np.float32)
        grad_emb = np.zeros((d, 256, K), np.float32)
        for j in range(d):
            t, info, n_cat = field_info[j]
            vals = X_bytes[idx, j]
            if t == "ordinal":
                z = info
                # linear[j,v] = w_lin * z[v], emb[j,v,u] = z[v] * v_emb[u]
                # d_loss/d_w_lin = Σ_b d_scores[b] * z[v_b]
                # d_loss/d_v_emb[u] = Σ_b d_scores[b] * z[v_b] * (emb_sum[b,u] - z[v_b]*v_emb[u])
                for b in range(B):
                    v = vals[b]
                    zv = z[v]
                    ds = d_scores[b]
                    grad_linear[j, v] += ds * zv
                    for u in range(K):
                        grad_emb[j, v, u] += ds * zv * (emb_sum[b, u] - zv * emb[j, 0, u])
            else:
                for b in range(B):
                    v = vals[b]
                    ds = d_scores[b]
                    grad_linear[j, v] += ds
                    for u in range(K):
                        grad_emb[j, v, u] += ds * (emb_sum[b, u] - emb_batch[b, j, u])
        # L2 regularization
        grad_linear += L2 * linear
        grad_emb += L2 * emb
        loss = (-(y_batch * np.log(probs + 1e-12) + (1 - y_batch) * np.log(1 - probs + 1e-12))).mean()
        loss += 0.5 * L2 * (linear ** 2).sum() + 0.5 * L2 * (emb ** 2).sum()
        return loss, grad_linear, grad_emb

    # Training loop
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            lin_batch, emb_batch = get_batch_feats(idx)
            y_batch = y[idx].astype(np.float32)
            loss, gl, ge = compute_loss_and_grad(lin_batch, emb_batch, y_batch)
            # Adam update
            grads_flat = [gl.ravel(), ge.ravel()]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads_flat)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # Update views
            linear[:] = params[0].reshape(d, 256)
            emb[:] = params[1].reshape(d, 256, K)

    # Export weights
    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Weights format: magic=0x464D0001, d, k, C; float32 linear[d][256]; float32 emb[d][256][k].
 * Score = Σ_j linear[j][x_j] + 0.5*(||Σ_j emb[j][x_j]||^2 - Σ_j ||emb[j][x_j]||^2).
 * Class 1 if score > 0 else 0. */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear_sum = 0.0f;
        float emb_sq_sum = 0.0f;
        for (int u = 0; u < K; u++) emb_sum[u] = 0.0f;

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            linear_sum += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float val = e[u];
                emb_sum[u] += val;
                emb_sq_sum += val * val;
            }
        }

        float emb_sum_sq = 0.0f;
        for (int u = 0; u < K; u++) emb_sum_sq += emb_sum[u] * emb_sum[u];
        float interaction = 0.5f * (emb_sum_sq - emb_sq_sum);
        float score = linear_sum + interaction;

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(emb_sum);
    return 0;
}
```