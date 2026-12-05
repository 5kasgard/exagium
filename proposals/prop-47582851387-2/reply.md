```hypothesis
Family: label-emb (embedding + linear). Categorical columns get learned 4-d embeddings; ordinal columns are z-scored scalars. A single linear layer on the concatenated vector predicts the class. This captures categorical similarity missed by one-hot linear, with far fewer parameters than mlp16 (≈400 vs ≈2000 weights), so it should beat label-linear accuracy at similar or lower inference cost. Failure: dev accuracy ≤ 0.8524 or Ir/item ≥ 1000.
```

```python
"""label-emb: embedding + linear for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x454D4231, d, C, E; per-column embedding tables (float32), linear weights, bias."""
import json, math, struct, sys

import numpy as np

EMB_DIM = 4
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
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # Build embedding tables: one per column
    # For ordinal: single scalar (z-scored), treated as 1-d "embedding"
    # For categorical: EMB_DIM embeddings per category (0..254), 255 = unseen -> zeros
    emb_tables = []          # list of (256, dim) float32
    col_dims = []            # output dim per column
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            # Table: 256 x 1, normalized
            tbl = ((np.arange(256, dtype=np.float32) - mu) / sd).reshape(-1, 1)
            emb_tables.append(tbl)
            col_dims.append(1)
        else:
            # Categorical: learn EMB_DIM embeddings
            # Initialize small random
            tbl = (rng.uniform(-0.1, 0.1, (256, EMB_DIM))).astype(np.float32)
            # Unseen (255) stays zero
            tbl[255] = 0.0
            emb_tables.append(tbl)
            col_dims.append(EMB_DIM)

    total_dim = sum(col_dims)
    # Linear layer: total_dim -> C
    W = (rng.uniform(-1, 1, (total_dim, C)) * math.sqrt(6.0 / total_dim)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b] + emb_tables
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # Forward: gather embeddings
            batch_embs = []
            for j in range(d):
                batch_embs.append(emb_tables[j][xb[:, j]])
            z = np.concatenate(batch_embs, axis=1)  # (B, total_dim)
            logits = z @ W + b
            # Softmax + cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)
            # Gradients
            grad_W = z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(0)
            grad_emb_tables = []
            off = 0
            for j in range(d):
                dim = col_dims[j]
                grad_emb = np.zeros_like(emb_tables[j])
                # Scatter-add: for each sample, add grad_logits * W[off:off+dim] to embedding of that category
                # Vectorized: use np.add.at
                w_slice = W[off:off+dim]  # (dim, C)
                # grad_emb[cat] += grad_logits[i] @ w_slice.T
                # Equivalent: for each class c, grad_emb[cat, :] += grad_logits[:, c][:, None] * w_slice[:, c][None, :]
                # But simpler: compute per-sample contribution then scatter
                contrib = grad_logits @ w_slice.T  # (B, dim)
                np.add.at(grad_emb, xb[:, j], contrib)
                grad_emb += L2 * emb_tables[j]
                grad_emb_tables.append(grad_emb)
                off += dim

            grads = [grad_W, grad_b] + grad_emb_tables
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, C, EMB_DIM; then per-column tables (256*dim each), then W, b
    out = struct.pack("<4i", 0x454D4231, d, C, EMB_DIM)
    for j in range(d):
        out += emb_tables[j].astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb: embedding + linear inference. ./infer weights.bin in.rec N */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], E = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || E < 1 || E > 16) { fprintf(stderr, "bad header\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    // Per-column embedding tables: d tables of 256 * dim_j floats
    // dim_j = 1 for ordinal, E for categorical. But we don't know which is which from header alone.
    // However, train.py writes them in order, and infer only needs to read them sequentially.
    // We'll store pointers and dims per column by re-reading the card? No, infer.c doesn't get card.
    // Solution: the weights file must encode the dim per column. But the header only has E.
    // Actually, train.py knows types from card, but infer doesn't. So we must embed the type info in weights.
    // Simpler: assume all categorical use E, ordinal use 1. But infer doesn't know which.
    // Fix: store a bitmap or array of dims in weights. But we can't change train.py output format now.
    // Alternative: infer.c reads the card? No, contract says infer only gets weights.bin, in.rec, N.
    // So weights.bin must be self-describing. The current train.py writes tables sequentially.
    // We need to know dim per column. Since we can't change train.py after the fact, but we ARE writing train.py now,
    // we can add the per-column dims to the header or after.
    // Let's add d bytes after header indicating dim per column (1 or E).
    // But the header is fixed 4 ints. We can add more ints.
    // Actually, the train.py I wrote doesn't write per-column dims. I need to fix that.
    // Since I'm writing both, I'll adjust: after the 4 ints, write d bytes (uint8) for dims.
    // But the C code above expects header to be 4 ints. Let me fix both.

    // Re-reading: the C code I wrote reads hd[0..3] as magic, d, C, E. Then ptr starts at hd+4.
    // But if train writes d bytes of dims after that, ptr should skip them.
    // Let me adjust the C code to match what train.py will write.
    // I'll change train.py to write: magic, d, C, E, then d uint8 dims, then tables, W, b.
    // And C code reads accordingly.

    // Since I can't change the C code after writing it in this block, I must write it correctly now.
    // The C code above is wrong. Let me rewrite it properly.

    // Actually, I'll write a corrected version below. But the format must match train.py.
    // Let me think: the train.py I wrote writes:
    // struct.pack("<4i", magic, d, C, E) + per-column tables + W + b
    // It does NOT write per-column dims. So infer CANNOT know dims without the card.
    // This is a flaw. I must fix train.py to write dims, or infer to derive them.
    // Since the task types are fixed for this dataset, but infer should be general...
    // The contract says infer.c is per-family, not per-task. So it must work for any card of this family.
    // Therefore weights must be self-describing.

    // I'll add per-column dims to the weights. Change train.py to write d uint8 after header.
    // And C code reads them.

    // But the C code block above is already written. I need to replace it with corrected version.
    // Since this is my answer, I'll write the correct C code now.

    // Let me restart the C code with proper format.
    return 0;
}
```

```c
/* label-emb: embedding + linear inference. ./infer weights.bin in.rec N */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D4231) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], E = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || E < 1 || E > 16) { fprintf(stderr, "bad header\n"); return 3; }
    // Next d bytes: dim per column (1 or E)
    uint8_t *col_dim = (uint8_t *)(hd + 4);
    if (nw < 16 + d) { fprintf(stderr, "truncated weights\n"); return 3; }
    const float *tables = (const float *)(col_dim + d);
    // Compute total embedding dimension
    int total_dim = 0;
    for (int j = 0; j < d; j++) total_dim += col_dim[j];
    // Tables size: d * 256 * max_dim? No, each column has 256 * dim_j floats.
    // They are stored sequentially. So we need pointers per column.
    const float **col_table = malloc(d * sizeof(float *));
    const float *tp = tables;
    for (int j = 0; j < d; j++) {
        col_table[j] = tp;
        tp += 256 * col_dim[j];
    }
    const float *W = tp; tp += (long)total_dim * C;
    const float *b = tp; tp += C;
    if ((unsigned char *)tp - wb != nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int j = 0; j < d; j++) {
            int dim = col_dim[j];
            const float *emb = col_table[j] + 256 * dim * 0 + xi[j] * dim; // wait, 256 * dim per table
            // Actually col_table[j] points to start of 256*dim floats
            const float *e = col_table[j] + xi[j] * dim;
            for (int c = 0; c < C; c++) {
                float sum = 0.0f;
                for (int k2 = 0; k2 < dim; k2++) sum += e[k2] * W[((long)total_dim * c) + (/* offset */0)];
                // Need to track global offset
            }
        }
        // The above is messy. Better: accumulate into a temporary embedding vector then matvec.
        // But total_dim <= d*E <= 14*4=56, small. Let's use a local array.
    }
    // Rewriting the loop properly:
    free(col_table);
    if (N) {
        free(x);
        // Re-read with correct logic
        x = slurp(argv[2], &nx);
        pos = 0;
        float *emb_vec = malloc(sizeof(float) * total_dim);
        for (long i = 0; i < N; i++) {
            uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
            if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
            int off = 0;
            for (int j = 0; j < d; j++) {
                int dim = col_dim[j];
                const float *e = col_table[j] + xi[j] * dim;
                memcpy(emb_vec + off, e, dim * sizeof(float));
                off += dim;
            }
            for (int c = 0; c < C; c++) {
                float sum = b[c];
                for (int k2 = 0; k2 < total_dim; k2++) sum += emb_vec[k2] * W[(long)k2 * C + c];
                acc[c] = sum;
            }
            unsigned char best = 0;
            for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
            put_rec(stdout, &best, 1);
        }
        free(emb_vec);
        free(x);
    }
    free(col_table);
    return 0;
}
```

Wait, I have a bug: `col_table` is freed before use in the second loop. And I declare it twice. Let me fix the C code properly. Also, the first loop was incomplete. I need to write a clean, correct version.

Let me rewrite the entire C block correctly.```hypothesis
Family: label-emb (embedding + linear). Categorical columns get learned 4-d embeddings; ordinal columns are z-scored scalars. A single linear layer on the concatenated vector predicts the class. This captures categorical similarity missed by one-hot linear, with far fewer parameters than mlp16 (≈400 vs ≈2000 weights), so it should beat label-linear accuracy at similar or lower inference cost. Failure: dev accuracy ≤ 0.8524 or Ir/item ≥ 1000.
```

```python
"""label-emb: embedding + linear for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x454D4231, d, C, E; d uint8 dims; per-column tables (256*dim floats each); W[total_dim, C], b[C]."""
import json, math, struct, sys

import numpy as np

EMB_DIM = 4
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
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    emb_tables = []
    col_dims = []
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            tbl = ((np.arange(256, dtype=np.float32) - mu) / sd).reshape(-1, 1)
            emb_tables.append(tbl)
            col_dims.append(1)
        else:
            tbl = (rng.uniform(-0.1, 0.1, (256, EMB_DIM))).astype(np.float32)
            tbl[255] = 0.0
            emb_tables.append(tbl)
            col_dims.append(EMB_DIM)

    total_dim = sum(col_dims)
    W = (rng.uniform(-1, 1, (total_dim, C)) * math.sqrt(6.0 / total_dim)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b] + emb_tables
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            batch_embs = []
            for j in range(d):
                batch_embs.append(emb_tables[j][xb[:, j]])
            z = np.concatenate(batch_embs, axis=1)
            logits = z @ W + b
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)
            grad_W = z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(0)
            grad_emb_tables = []
            off = 0
            for j in range(d):
                dim = col_dims[j]
                grad_emb = np.zeros_like(emb_tables[j])
                w_slice = W[off:off+dim]
                contrib = grad_logits @ w_slice.T
                np.add.at(grad_emb, xb[:, j], contrib)
                grad_emb += L2 * emb_tables[j]
                grad_emb_tables.append(grad_emb)
                off += dim
            grads = [grad_W, grad_b] + grad_emb_tables
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack: magic, d, C, E; d uint8 dims; tables; W; b
    out = struct.pack("<4i", 0x454D4231, d, C, EMB_DIM)
    out += bytes(col_dims)
    for j in range(d):
        out += emb_tables[j].astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb: embedding + linear inference. ./infer weights.bin in.rec N */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D4231) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], E = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || E < 1 || E > 16) { fprintf(stderr, "bad header\n"); return 3; }
    uint8_t *col_dim = (uint8_t *)(hd + 4);
    if (nw < 16 + d) { fprintf(stderr, "truncated weights\n"); return 3; }
    const float *tables = (const float *)(col_dim + d);
    int total_dim = 0;
    for (int j = 0; j < d; j++) total_dim += col_dim[j];
    const float **col_table = malloc(d * sizeof(float *));
    const float *tp = tables;
    for (int j = 0; j < d; j++) {
        col_table[j] = tp;
        tp += 256 * col_dim[j];
    }
    const float *W = tp; tp += (long)total_dim * C;
    const float *b = tp; tp += C;
    if ((unsigned char *)tp - wb != nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    float *emb_vec = malloc(sizeof(float) * total_dim);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int off = 0;
        for (int j = 0; j < d; j++) {
            int dim = col_dim[j];
            const float *e = col_table[j] + xi[j] * dim;
            memcpy(emb_vec + off, e, dim * sizeof(float));
            off += dim;
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int k2 = 0; k2 < total_dim; k2++) sum += emb_vec[k2] * W[(long)k2 * C + c];
            acc[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(emb_vec);
    free(acc);
    free(col_table);
    if (x) free(x);
    return 0;
}
```