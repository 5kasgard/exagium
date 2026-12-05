```hypothesis
Family: label-embedding (logistic regression with learned categorical embeddings).  
Why: Adult has 8 categorical columns with up to ~40 values each; one-hot (label-linear) creates a wide sparse input, while low-dimensional embeddings capture similarity and reduce parameters.  
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or inference cost ≥ 2× label-linear.
```
```python
"""label-embedding: logistic regression with per-category embeddings for categorical columns,
z-scored ordinal columns. Embedding size E=8. Adam, same budget as label-linear.
Weights format: magic 0x454D4244, d, E, C; then per column: type (0 ord, 1 cat),
if ord: mean,std; if cat: n_cat, then (n_cat+1)*E floats (last row = unseen=255);
then W[total_dim, C], b[C] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

E = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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

    # Build column specs
    col_spec = []
    total_dim = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            col_spec.append(("ord", mu, sd, 1))
            total_dim += 1
        else:
            vals = np.unique(X[:, j])
            n_cat = len(vals)
            # map original value -> 0..n_cat-1, 255 -> n_cat (unseen)
            mapping = np.full(256, n_cat, dtype=np.int32)
            mapping[vals] = np.arange(n_cat)
            # init embedding (n_cat+1, E)
            emb = (rng.uniform(-1, 1, (n_cat + 1, E)) * math.sqrt(6.0 / (n_cat + 1))).astype(np.float32)
            col_spec.append(("cat", mapping, emb, E))
            total_dim += E

    # Parameters: embeddings (for cat), W, b
    params = []
    param_shapes = []
    for spec in col_spec:
        if spec[0] == "cat":
            params.append(spec[2])
            param_shapes.append(spec[2].shape)
    W = np.zeros((total_dim, C), np.float32)
    b = np.zeros(C, np.float32)
    params.append(W)
    params.append(b)
    param_shapes.append(W.shape)
    param_shapes.append(b.shape)

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            # forward: build Z
            Z = np.empty((bs, total_dim), np.float32)
            col_offset = 0
            for j, spec in enumerate(col_spec):
                if spec[0] == "ord":
                    mu, sd, dim = spec[1], spec[2], spec[3]
                    Z[:, col_offset] = (xb[:, j].astype(np.float32) - mu) / sd
                    col_offset += dim
                else:
                    mapping, emb, dim = spec[1], spec[2], spec[3]
                    cat_idx = mapping[xb[:, j]]
                    Z[:, col_offset:col_offset + dim] = emb[cat_idx]
                    col_offset += dim

            logits = Z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            dlogits = (probs / bs).astype(np.float32)

            # gradients
            grads = []
            dZ = dlogits @ W.T
            col_offset = 0
            param_idx = 0
            for spec in col_spec:
                if spec[0] == "ord":
                    # no params for ordinal
                    col_offset += spec[3]
                else:
                    mapping, emb, dim = spec[1], spec[2], spec[3]
                    # gradient for embedding
                    g_emb = np.zeros_like(emb)
                    np.add.at(g_emb, mapping[xb[:, j]], dZ[:, col_offset:col_offset + dim])
                    g_emb += L2 * emb
                    grads.append(g_emb)
                    col_offset += dim
            # W, b
            gW = Z.T @ dlogits + L2 * W
            gb = dlogits.sum(axis=0)
            grads.append(gW)
            grads.append(gb)

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = bytearray()
    out += struct.pack("<4I", 0x454D4244, d, E, C)
    for spec in col_spec:
        if spec[0] == "ord":
            out += struct.pack("<Bff", 0, spec[1], spec[2])
        else:
            mapping, emb = spec[1], spec[2]
            n_cat = emb.shape[0] - 1
            out += struct.pack("<BI", 1, n_cat)
            out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-embedding inference: ./infer weights.bin in.rec N */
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
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x454D4244) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }

    const unsigned char *ptr = wb + 16;
    long wrem = nw - 16;

    struct Col {
        int type;          // 0 ord, 1 cat
        float mean, std;   // ord
        int n_cat;         // cat
        const float *emb;  // cat: (n_cat+1)*E
    } cols[14];
    int total_dim = 0;
    for (int j = 0; j < d; j++) {
        if (wrem < 1) { fprintf(stderr, "truncated weights\n"); return 3; }
        int type = *ptr++; wrem--;
        if (type == 0) {
            if (wrem < 8) { fprintf(stderr, "truncated ord\n"); return 3; }
            float mean = *(const float *)ptr; ptr += 4;
            float std  = *(const float *)ptr; ptr += 4;
            wrem -= 8;
            cols[j] = (struct Col){0, mean, std, 0, NULL};
            total_dim += 1;
        } else if (type == 1) {
            if (wrem < 4) { fprintf(stderr, "truncated cat header\n"); return 3; }
            int n_cat = *(const int *)ptr; ptr += 4; wrem -= 4;
            long emb_bytes = (long)(n_cat + 1) * E * 4;
            if (wrem < emb_bytes) { fprintf(stderr, "truncated emb\n"); return 3; }
            const float *emb = (const float *)ptr; ptr += emb_bytes; wrem -= emb_bytes;
            cols[j] = (struct Col){1, 0, 0, n_cat, emb};
            total_dim += E;
        } else {
            fprintf(stderr, "unknown col type\n"); return 3;
        }
    }
    long W_bytes = (long)total_dim * C * 4;
    long b_bytes = (long)C * 4;
    if (wrem != W_bytes + b_bytes) { fprintf(stderr, "bad weights size %ld vs %ld\n", wrem, W_bytes + b_bytes); return 3; }
    const float *W = (const float *)ptr; ptr += W_bytes;
    const float *b = (const float *)ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * total_dim);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int off = 0;
        for (int j = 0; j < d; j++) {
            struct Col *c = &cols[j];
            if (c->type == 0) {
                z[off++] = (xi[j] - c->mean) / c->std;
            } else {
                int idx = (xi[j] == 255) ? c->n_cat : xi[j];
                const float *row = c->emb + (long)idx * E;
                for (int e = 0; e < E; e++) z[off++] = row[e];
            }
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int t = 0; t < total_dim; t++) {
            float zt = z[t];
            for (int c = 0; c < C; c++) scores[c] += zt * W[(long)t * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```