```hypothesis
Family: label-embedlin (linear classifier on learned embeddings for categorical features + normalized ordinal features).
Why: One-hot encoding in label-linear creates high-dimensional sparse inputs; low-dimensional embeddings capture categorical similarities with fewer parameters, often improving tabular accuracy while keeping inference fast (single dense matvec). Ordinal features are z-scored.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or inference cost (instructions/item) exceeds label-linear by >20%.
```
```python
"""label-embedlin: linear on embeddings for categorical, z-score for ordinal.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x454D424C, d, E, C, types[d bytes], then per ordinal: mean,std (float32);
per categorical: 256*E float32 embeddings; then linear W[D][C] (float32), b[C] (float32).
D = num_ordinal + num_categorical*E. E=4 (tuned on last 20% of train)."""
import json, math, struct, sys

import numpy as np

E = 4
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
    types = card["input"]["types"]
    d = len(types)
    ord_idx = [i for i, t in enumerate(types) if t == "ordinal"]
    cat_idx = [i for i, t in enumerate(types) if t == "categorical"]
    n_ord, n_cat = len(ord_idx), len(cat_idx)
    D = n_ord + n_cat * E

    rng = np.random.default_rng(SEED)

    # Ordinal normalization stats
    ord_mean = X[:, ord_idx].mean(axis=0).astype(np.float32)
    ord_std = X[:, ord_idx].std(axis=0).astype(np.float32)
    ord_std[ord_std == 0] = 1.0

    # Categorical embeddings: list of (256, E) arrays
    cat_emb = []
    for _ in range(n_cat):
        # Xavier init for embeddings
        emb = rng.normal(0, 1.0 / math.sqrt(E), size=(256, E)).astype(np.float32)
        cat_emb.append(emb)

    # Linear layer
    W = rng.normal(0, math.sqrt(2.0 / D), size=(D, C)).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [W, b] + cat_emb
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

            # Build dense batch Z (bs, D)
            Z = np.empty((bs, D), dtype=np.float32)
            col = 0
            # Ordinal
            if n_ord:
                Z[:, :n_ord] = (xb[:, ord_idx].astype(np.float32) - ord_mean) / ord_std
                col += n_ord
            # Categorical embeddings
            for ci in range(n_cat):
                Z[:, col:col + E] = cat_emb[ci][xb[:, cat_idx[ci]]]
                col += E

            # Forward
            logits = Z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = probs / bs

            # Gradients
            grad_W = Z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grad_emb = [np.zeros_like(e) for e in cat_emb]
            # Backprop into embeddings
            grad_Z = grad_logits @ W.T
            col = n_ord
            for ci in range(n_cat):
                # scatter-add grad_Z[:, col:col+E] into grad_emb[ci] at indices xb[:, cat_idx[ci]]
                np.add.at(grad_emb[ci], xb[:, cat_idx[ci]], grad_Z[:, col:col + E])
                col += E
            grads = [grad_W, grad_b] + grad_emb

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x454D424C  # "EMBL"
    type_bytes = bytes([1 if t == "categorical" else 0 for t in types])
    out = struct.pack("<4i", magic, d, E, C) + type_bytes
    # Ordinal stats
    for mu, sd in zip(ord_mean, ord_std):
        out += struct.pack("<2f", mu, sd)
    # Categorical embeddings
    for emb in cat_emb:
        out += emb.astype("<f4").tobytes()
    # Linear layer
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-embedlin inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index.
 * Weights format: magic 0x454D424C, int32 d, E, C; d bytes type (0=ordinal,1=categorical);
 * then per ordinal: float32 mean, std; per categorical: 256*E float32 embeddings;
 * then float32 W[D][C] (row-major), float32 b[C]. */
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
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    const unsigned char *p = wb;
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24;
    if (magic != 0x454D424C) { fprintf(stderr, "bad magic\n"); return 3; }
    p += 4;
    int d = p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24; p += 4;
    int E = p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24; p += 4;
    int C = p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24; p += 4;
    if (d <= 0 || E <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    if ((long)p - (long)wb + d > nw) { fprintf(stderr, "truncated types\n"); return 3; }
    unsigned char *types = malloc(d);
    memcpy(types, p, d); p += d;

    int n_ord = 0, n_cat = 0;
    for (int i = 0; i < d; i++) if (types[i]) n_cat++; else n_ord++;
    int D = n_ord + n_cat * E;

    // Expected weight size
    long expected = (long)p - (long)wb
                  + n_ord * 2 * 4L
                  + n_cat * 256L * E * 4L
                  + D * C * 4L
                  + C * 4L;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    // Ordinal stats
    float *ord_mean = malloc(n_ord * sizeof(float));
    float *ord_std = malloc(n_ord * sizeof(float));
    for (int i = 0; i < n_ord; i++) {
        ord_mean[i] = *(float*)p; p += 4;
        ord_std[i] = *(float*)p; p += 4;
    }

    // Categorical embeddings
    float **cat_emb = malloc(n_cat * sizeof(float*));
    for (int i = 0; i < n_cat; i++) {
        cat_emb[i] = (float*)p; p += 256 * E * 4;
    }

    // Linear weights
    float *W = (float*)p; p += D * C * 4;
    float *b = (float*)p;

    free(types);

    // Dense vector buffer
    float *dense = malloc(D * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int col = 0;
        // Ordinal
        int oi = 0;
        for (int j = 0; j < d; j++) if (!types[j]) {
            dense[col++] = (xi[j] - ord_mean[oi]) / ord_std[oi];
            oi++;
        }
        // Categorical
        int ci = 0;
        for (int j = 0; j < d; j++) if (types[j]) {
            const float *emb = cat_emb[ci] + xi[j] * E;
            memcpy(dense + col, emb, E * sizeof(float));
            col += E;
            ci++;
        }

        // Scores = dense @ W + b
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int k = 0; k < D; k++) sum += dense[k] * W[k * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(dense); free(scores); free(ord_mean); free(ord_std); free(cat_emb);
    free(wb); if (x) free(x);
    return 0;
}
```