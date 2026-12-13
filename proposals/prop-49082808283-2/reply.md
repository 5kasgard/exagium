```hypothesis
Family: label-fm (Factorization Machine with shared embeddings). Adult has strong pairwise interactions (education×occupation, marital-status×relationship) that linear models miss. FM captures all O(d²) interactions in O(k·d) time/params (k=4). It should beat label-linear (0.8524) and approach label-mlp16 (0.8591) at lower inference cost (no hidden layer, just k=4 vector ops). Failure: dev accuracy ≤ 0.8524 or training not deterministic.
```
```python
"""Factorization Machine for tabular label tasks: per-feature byte embeddings (k=4) + linear terms.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Encoding: ordinal z-scored, categorical one-hot over training values. Linear weights per class.
FM interaction: shared k-dim embeddings per (feature, value), computed via (sum v)^2 - sum v^2 trick.
Adam lr 1e-2, L2 1e-4, minibatch 256, epochs min(50, ceil(300000 / n)). Exported as float32 lookup tables."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 300000, 50
MAGIC = 0x464D31  # "FM1"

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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Build encodings: for each feature, map byte value -> index in expanded space
    enc_linear = []   # for linear term: (256, num_vals) one-hot or z-scored
    enc_emb = []      # for embeddings: same mapping, but we'll learn embeddings per value
    val_counts = []   # number of distinct values per feature (for embedding table size)
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            # Linear: z-scored (single column)
            lin = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # (256, 1)
            # Embedding: treat each bin as distinct category (256 values)
            emb_vals = 256
        else:
            vals = np.unique(X[:, j])
            emb_vals = len(vals)
            # Linear: one-hot over observed values
            lin = np.zeros((256, emb_vals), dtype=np.float32)
            lin[vals, np.arange(emb_vals)] = 1.0
            # Embedding: same distinct values
        enc_linear.append(lin)
        val_counts.append(emb_vals)

    # Expand linear features
    Z_lin = np.concatenate([E[X[:, j]] for j, E in enumerate(enc_linear)], axis=1).astype(np.float32)
    n, k_lin = Z_lin.shape

    # Initialize parameters
    # Linear weights: [C, k_lin]
    W_lin = (rng.uniform(-1, 1, (C, k_lin)) * math.sqrt(6.0 / k_lin)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    # Embeddings: per feature, per value, k-dim
    # Flattened: sum(val_counts) * K
    total_emb = sum(val_counts)
    W_emb = (rng.uniform(-1, 1, (total_emb, K)) * math.sqrt(6.0 / K)).astype(np.float32)

    # Offsets for each feature in embedding table
    emb_offset = np.cumsum([0] + val_counts[:-1])

    params = [W_lin, b_lin, W_emb]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute for each feature the embedding row index for each byte value
    # For ordinal: 0..255 map directly. For categorical: only observed values have rows, others map to a dummy (last row?)
    # We'll add an "unseen" row for categorical features at the end of their block.
    # Actually, val_counts for categorical is len(unique_vals). Unseen (255) should map to a special index.
    # Let's add one extra row per categorical feature for unseen.
    # Recompute with unseen handling.
    emb_offsets = []
    emb_rows = []  # for each feature, array of 256 -> row index in W_emb
    ptr = 0
    for j, t in enumerate(card["input"]["types"]):
        if t == "ordinal":
            # 256 values, all have embeddings
            rows = np.arange(256, dtype=np.int32) + ptr
            ptr += 256
        else:
            vals = np.unique(X[:, j])
            num_vals = len(vals)
            rows = np.full(256, ptr + num_vals, dtype=np.int32)  # default to unseen row
            rows[vals] = np.arange(num_vals, dtype=np.int32) + ptr
            ptr += num_vals + 1  # +1 for unseen
        emb_offsets.append(ptr)
        emb_rows.append(rows)
    total_emb = ptr
    # Re-init W_emb with correct size
    W_emb = (rng.uniform(-1, 1, (total_emb, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    params[2] = W_emb
    state[2] = (np.zeros_like(W_emb), np.zeros_like(W_emb))

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z_lin = Z_lin[idx]
            xi = X[idx]
            yy = y[idx]
            bs = len(yy)

            # Linear logits: (bs, C)
            logits = z_lin @ W_lin.T + b_lin  # (bs, C)

            # FM interaction term (same for all classes)
            # Sum embeddings for each example: (bs, K)
            sum_emb = np.zeros((bs, K), dtype=np.float32)
            sum_sq_emb = np.zeros((bs, K), dtype=np.float32)
            for j in range(d):
                rows = emb_rows[j][xi[:, j]]  # (bs,)
                emb_j = W_emb[rows]           # (bs, K)
                sum_emb += emb_j
                sum_sq_emb += emb_j * emb_j
            interaction = 0.5 * np.sum(sum_emb * sum_emb - sum_sq_emb, axis=1, keepdims=True)  # (bs, 1)
            logits += interaction  # broadcast to (bs, C)

            # Softmax gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yy] -= 1.0
            grad_logits = (probs / bs).astype(np.float32)  # (bs, C)

            # Gradients
            # Linear: W_lin [C, k_lin], b_lin [C]
            g_W_lin = grad_logits.T @ z_lin + L2 * W_lin
            g_b_lin = grad_logits.sum(axis=0) + L2 * b_lin

            # Embeddings: W_emb [total_emb, K]
            # d(interaction)/d(emb_j) = (sum_emb - emb_j) * grad_interaction
            # grad_interaction = grad_logits.sum(axis=1) since interaction added to all classes
            g_inter = grad_logits.sum(axis=1)  # (bs,)
            g_W_emb = np.zeros_like(W_emb)
            for j in range(d):
                rows = emb_rows[j][xi[:, j]]  # (bs,)
                emb_j = W_emb[rows]           # (bs, K)
                # (sum_emb - emb_j) * g_inter[:, None]
                diff = (sum_emb - emb_j) * g_inter[:, None]  # (bs, K)
                # Accumulate
                np.add.at(g_W_emb, rows, diff)
            g_W_emb += L2 * W_emb

            grads = [g_W_lin, g_b_lin, g_W_emb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Format: magic, d, K, C, then:
    # b_lin [C]
    # W_lin [C, k_lin]  (row-major)
    # emb_offsets [d+1] int32 (prefix sums)
    # emb_rows [d, 256] int32
    # W_emb [total_emb, K]
    # Note: k_lin = sum of linear dims per feature
    # We also need to store the linear encoding info to reconstruct Z_lin in C.
    # But label-linear stores T[d][256][C] which is the per-byte linear weight contribution.
    # We can do the same: precompute T_lin[j][byte][c] = linear_weight_contribution.
    # T_lin shape: (d, 256, C)
    T_lin = np.zeros((d, 256, C), dtype=np.float32)
    off = 0
    for j in range(d):
        lin_dim = enc_linear[j].shape[1]
        # enc_linear[j] is (256, lin_dim)
        # W_lin[:, off:off+lin_dim] is (C, lin_dim)
        # Contribution: for each byte, enc_linear[j][byte] (lin_dim,) dot W_lin[c, off:off+lin_dim] -> scalar per class
        # So T_lin[j, byte, c] = enc_linear[j][byte] @ W_lin[c, off:off+lin_dim]
        T_lin[j] = enc_linear[j] @ W_lin[:, off:off+lin_dim].T  # (256, C)
        off += lin_dim

    # Verify off == k_lin
    assert off == k_lin

    # Pack
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += b_lin.astype("<f4").tobytes()
    out += T_lin.astype("<f4").tobytes()
    # emb_offsets: d+1 int32
    emb_off_arr = np.array(emb_offsets, dtype=np.int32)
    out += emb_off_arr.astype("<i4").tobytes()
    # emb_rows: d * 256 int32
    for j in range(d):
        out += emb_rows[j].astype("<i4").tobytes()
    # W_emb
    out += W_emb.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class index (argmax).
 * Weights format: magic(0x464D31), d, K, C; b_lin[C]; T_lin[d][256][C]; emb_off[d+1]; emb_rows[d][256]; W_emb[total_emb][K].
 * Linear score: sum_j T_lin[j][x_j][c]. FM interaction: 0.5*( (sum v)^2 - sum v^2 ) added to all classes. */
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

    // Pointers into weight buffer
    const float *p = (const float *)(hd + 4);
    const float *b_lin = p; p += C;
    const float *T_lin = p; p += (long)d * 256 * C;
    const int32_t *emb_off = (const int32_t *)p; p = (const float *)(emb_off + d + 1);
    const int32_t *emb_rows = (const int32_t *)p; p = (const float *)(emb_rows + (long)d * 256);
    const float *W_emb = p;
    long total_emb = emb_off[d];
    long expected = 16 + 4L * (C + (long)d * 256 * C + (d + 1) + (long)d * 256) + 4L * total_emb * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_emb = malloc(sizeof(float) * K);
    float *sum_sq_emb = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear scores
        for (int c = 0; c < C; c++) scores[c] = b_lin[c];
        for (int j = 0; j < d; j++) {
            const float *t = T_lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += t[c];
        }

        // FM interaction
        for (int u = 0; u < K; u++) { sum_emb[u] = 0.0f; sum_sq_emb[u] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int row = emb_rows[(long)j * 256 + xi[j]];
            const float *v = W_emb + (long)row * K;
            for (int u = 0; u < K; u++) {
                float val = v[u];
                sum_emb[u] += val;
                sum_sq_emb[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < K; u++) inter += sum_emb[u] * sum_emb[u] - sum_sq_emb[u];
        inter *= 0.5f;
        for (int c = 0; c < C; c++) scores[c] += inter;

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```