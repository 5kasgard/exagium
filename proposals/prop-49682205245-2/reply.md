```hypothesis
Family: label-emb (embedding-based linear model). Each categorical feature gets a learned dense embedding (dim=4); ordinal features are z-scored. A single linear layer on the concatenated embeddings + ordinal features classifies. Beats label-linear by representing categorical semantics in low dimensions; matches label-mlp16 accuracy at lower inference cost (no hidden layer, just embedding lookups + dot product). Fails if dev accuracy ≤ 0.8524 or Ir/item > 1000.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
D = 4           # embedding dimension per categorical feature
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 256
EPOCHS = 30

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

    cat_indices = [j for j, t in enumerate(types) if t == "categorical"]
    ord_indices = [j for j, t in enumerate(types) if t == "ordinal"]
    num_cat = len(cat_indices)
    num_ord = len(ord_indices)
    total_dim = num_cat * D + num_ord

    # Ordinal normalization stats
    ord_mean = np.zeros(num_ord, np.float32)
    ord_std = np.ones(num_ord, np.float32)
    for idx, j in enumerate(ord_indices):
        v = X[:, j].astype(np.float32)
        ord_mean[idx] = v.mean()
        ord_std[idx] = v.std() or 1.0

    rng = np.random.default_rng(SEED)
    # Embeddings: (num_cat, 256, D)
    emb = rng.normal(0, 0.01, size=(num_cat, 256, D)).astype(np.float32)
    # Output layer
    W = rng.normal(0, math.sqrt(2.0 / total_dim), size=(total_dim, C)).astype(np.float32)
    b = np.zeros(C, np.float32)

    # Adam state
    m_emb = np.zeros_like(emb)
    v_emb = np.zeros_like(emb)
    m_W = np.zeros_like(W)
    v_W = np.zeros_like(W)
    m_b = np.zeros_like(b)
    v_b = np.zeros_like(b)

    n = X.shape[0]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            # Forward: build hidden vector
            h = np.zeros((B, total_dim), np.float32)
            off = 0
            for ci, j in enumerate(cat_indices):
                h[:, off:off+D] = emb[ci, xb[:, j]]
                off += D
            for oi, j in enumerate(ord_indices):
                h[:, off] = (xb[:, j].astype(np.float32) - ord_mean[oi]) / ord_std[oi]
                off += 1

            # Logits + softmax CE
            logits = h @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Gradients
            grad_W = h.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)

            grad_emb = np.zeros_like(emb)
            off = 0
            for ci, j in enumerate(cat_indices):
                grad_h_cat = grad_logits @ W[off:off+D].T
                np.add.at(grad_emb[ci], xb[:, j], grad_h_cat)
                off += D
            grad_emb += L2 * emb  # L2 on all embedding vectors

            t += 1
            # Adam updates
            m_emb = beta1 * m_emb + (1 - beta1) * grad_emb
            v_emb = beta2 * v_emb + (1 - beta2) * grad_emb * grad_emb
            m_emb_hat = m_emb / (1 - beta1 ** t)
            v_emb_hat = v_emb / (1 - beta2 ** t)
            emb -= LR * m_emb_hat / (np.sqrt(v_emb_hat) + eps)

            m_W = beta1 * m_W + (1 - beta1) * grad_W
            v_W = beta2 * v_W + (1 - beta2) * grad_W * grad_W
            m_W_hat = m_W / (1 - beta1 ** t)
            v_W_hat = v_W / (1 - beta2 ** t)
            W -= LR * m_W_hat / (np.sqrt(v_W_hat) + eps)

            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * grad_b * grad_b
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + eps)

    # Write weights.bin
    magic = 0x454D424C  # 'L','B','M','E' little-endian
    feature_types = bytearray(1 if t == "categorical" else 0 for t in types)
    # Header: magic(u32), d(u8), D(u8), C(u8), num_cat(u8), feature_types[14], pad[2] = 24 bytes
    header = struct.pack("<IBBBB14sxx", magic, d, D, C, num_cat, feature_types)

    out = bytearray()
    out += header

    # Per-feature data
    cat_ptr = 0
    ord_ptr = 0
    for j, t in enumerate(types):
        if t == "categorical":
            out += emb[cat_ptr].astype("<f4").tobytes()
            cat_ptr += 1
        else:
            out += struct.pack("<ff", ord_mean[ord_ptr], ord_std[ord_ptr])
            ord_ptr += 1

    # Output layer
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    if (nw < 24) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x454D424C) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int d = wb[4];
    int D = wb[5];
    int C = wb[6];
    int num_cat = wb[7];
    const unsigned char *feature_types = wb + 8;
    if (d != 14 || C != 2) { fprintf(stderr, "bad weights: d or C mismatch\n"); return 3; }

    int num_ord = d - num_cat;
    int total_dim = num_cat * D + num_ord;

    const float *feature_data = (const float *)(wb + 24);
    long feature_floats = 0;
    for (int j = 0; j < d; j++) {
        if (feature_types[j]) feature_floats += 256 * D;
        else feature_floats += 2;
    }
    const float *W = feature_data + feature_floats;
    const float *b = W + (long)total_dim * C;

    long expected_bytes = 24 + feature_floats * 4 + total_dim * C * 4 + C * 4;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *h = malloc(total_dim * sizeof(float));
    if (!h) { fprintf(stderr, "oom\n"); return 3; }

    int *h_offset = malloc(d * sizeof(int));
    const float **feature_ptr = malloc(d * sizeof(float*));
    int h_off = 0;
    const float *fptr = feature_data;
    for (int j = 0; j < d; j++) {
        h_offset[j] = h_off;
        feature_ptr[j] = fptr;
        if (feature_types[j]) {
            h_off += D;
            fptr += 256 * D;
        } else {
            h_off += 1;
            fptr += 2;
        }
    }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            if (feature_types[j]) {
                const float *emb_row = feature_ptr[j] + xi[j] * D;
                for (int u = 0; u < D; u++) h[h_offset[j] + u] = emb_row[u];
            } else {
                float mean = feature_ptr[j][0];
                float std = feature_ptr[j][1];
                h[h_offset[j]] = (xi[j] - mean) / std;
            }
        }

        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = b[c];
            for (int u = 0; u < total_dim; u++) {
                score += h[u] * W[(long)u * C + c];
            }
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