```hypothesis
Family: label-embed (embedding + linear for tabular data).
Why: Categorical features like native-country (40 categories) are one-hot in label-linear, wasting capacity and overfitting; dense embeddings (8-dim) share statistical strength across categories and handle unseen (255) via a dedicated vector. The model remains a single linear layer on concatenated [ordinal, embeddings], so inference is a few hundred FLOPs (lookup + dot product), faster than label-mlp16. Fixed hyperparameters (embed_dim=8, lr=0.03, Adam, 24 epochs) avoid tuning-split complexity while being strong defaults.
Failure signal: Dev accuracy <= 0.8524 (label-linear) or inference cost >= label-mlp16 (2325 Ir/item).
```

```python
import json, math, struct, sys
import numpy as np

EMBED_DIM = 8
SEED = 1
LR = 0.03
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    ordinal_mask = [t == "ordinal" for t in types]
    categorical_mask = [t == "categorical" for t in types]
    num_ordinal = sum(ordinal_mask)
    num_categorical = sum(categorical_mask)

    ordinal_mean = np.zeros(d, np.float32)
    ordinal_std = np.ones(d, np.float32)
    for j in range(d):
        if ordinal_mask[j]:
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std()
            ordinal_mean[j] = mu
            ordinal_std[j] = sd if sd > 0 else 1.0

    cat_lookup = []
    cat_num_cats = []
    embeddings = []
    for j in range(d):
        if categorical_mask[j]:
            unique_vals = np.unique(X[:, j])
            K = len(unique_vals)
            cat_num_cats.append(K)
            lookup = np.full(256, K, dtype=np.int32)
            lookup[unique_vals] = np.arange(K, dtype=np.int32)
            cat_lookup.append(lookup)
            emb = rng.normal(0, 0.01, size=(K + 1, EMBED_DIM)).astype(np.float32)
            embeddings.append(emb)
        else:
            cat_lookup.append(None)
            cat_num_cats.append(0)
            embeddings.append(None)

    total_dim = num_ordinal + num_categorical * EMBED_DIM

    W = rng.normal(0, np.sqrt(2.0 / total_dim), size=(total_dim, C)).astype(np.float32)
    b = np.zeros(C, np.float32)

    emb_params = embeddings
    lin_params = [W, b]
    all_params = emb_params + lin_params
    state_m = [np.zeros_like(p) for p in all_params]
    state_v = [np.zeros_like(p) for p in all_params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    ord_indices = [j for j in range(d) if ordinal_mask[j]]
    cat_indices = [j for j in range(d) if categorical_mask[j]]

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            Z = np.zeros((B, total_dim), np.float32)
            z_idx = 0
            for j in ord_indices:
                Z[:, z_idx] = (X_batch[:, j].astype(np.float32) - ordinal_mean[j]) / ordinal_std[j]
                z_idx += 1
            for cat_pos, j in enumerate(cat_indices):
                cat_idx = cat_lookup[j][X_batch[:, j]]
                Z[:, z_idx:z_idx + EMBED_DIM] = embeddings[cat_pos][cat_idx]
                z_idx += EMBED_DIM

            logits = Z @ W + b
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(B), y_batch] -= 1.0
            dlogits /= B

            dW = Z.T @ dlogits + L2 * W
            db = dlogits.sum(axis=0)
            dZ = dlogits @ W.T

            demb_list = []
            z_idx = num_ordinal
            for cat_pos, j in enumerate(cat_indices):
                dZ_cat = dZ[:, z_idx:z_idx + EMBED_DIM]
                cat_idx_batch = cat_lookup[j][X_batch[:, j]]
                demb = np.zeros_like(embeddings[cat_pos])
                np.add.at(demb, cat_idx_batch, dZ_cat)
                demb += L2 * embeddings[cat_pos]
                demb_list.append(demb)
                z_idx += EMBED_DIM

            grads = demb_list + [dW, db]
            t += 1
            for i, (p, gr) in enumerate(zip(all_params, grads)):
                m, v = state_m[i], state_v[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x454D4244
    header = struct.pack("<6i", magic, d, num_categorical, num_ordinal, EMBED_DIM, C)
    out = bytearray(header)
    cat_ptr = 0
    for j in range(d):
        if ordinal_mask[j]:
            out += struct.pack("<i", 0)
            out += struct.pack("<2f", ordinal_mean[j], ordinal_std[j])
        else:
            out += struct.pack("<i", 1)
            K = cat_num_cats[cat_ptr]
            out += struct.pack("<i", K)
            emb = embeddings[cat_ptr].astype("<f4")
            out += emb.tobytes()
            cat_ptr += 1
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], num_categorical = hd[2], num_ordinal = hd[3], embed_dim = hd[4], C = hd[5];
    if (d != 14 || C != 2 || num_ordinal + num_categorical != d) { fprintf(stderr, "bad header\n"); return 3; }
    int total_dim = num_ordinal + num_categorical * embed_dim;

    const unsigned char *ptr = (const unsigned char *)(hd + 6);
    const unsigned char *end = (const unsigned char *)hd + nw;

    int feature_type[14];
    float ordinal_mean[14], ordinal_std[14];
    int cat_num_cats[14];
    const float *cat_embeddings[14];

    int cat_count = 0, ord_count = 0;
    for (int j = 0; j < d; j++) {
        if (ptr + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        int type = *(const int32_t *)ptr; ptr += 4;
        feature_type[j] = type;
        if (type == 0) {
            if (ptr + 8 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
            ordinal_mean[j] = *(const float *)ptr; ptr += 4;
            ordinal_std[j] = *(const float *)ptr; ptr += 4;
            ord_count++;
        } else if (type == 1) {
            if (ptr + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
            int K = *(const int32_t *)ptr; ptr += 4;
            cat_num_cats[j] = K;
            cat_embeddings[j] = (const float *)ptr;
            ptr += 4L * (K + 1) * embed_dim;
            cat_count++;
        } else {
            fprintf(stderr, "unknown feature type\n"); return 3;
        }
    }
    if (cat_count != num_categorical || ord_count != num_ordinal) { fprintf(stderr, "count mismatch\n"); return 3; }

    if (ptr + 4L * total_dim * C > end) { fprintf(stderr, "truncated weights\n"); return 3; }
    const float *W = (const float *)ptr;
    ptr += 4L * total_dim * C;
    if (ptr + 4L * C > end) { fprintf(stderr, "truncated weights\n"); return 3; }
    const float *b = (const float *)ptr;
    ptr += 4L * C;
    if (ptr != end) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float z[224];
        int z_idx = 0;
        for (int j = 0; j < d; j++) {
            if (feature_type[j] == 0) {
                z[z_idx++] = (xi[j] - ordinal_mean[j]) / ordinal_std[j];
            } else {
                int cat_idx = xi[j];
                if (cat_idx >= cat_num_cats[j]) cat_idx = cat_num_cats[j];
                const float *emb = cat_embeddings[j] + (long)cat_idx * embed_dim;
                for (int e = 0; e < embed_dim; e++) {
                    z[z_idx++] = emb[e];
                }
            }
        }

        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = b[c];
            for (int idx = 0; idx < total_dim; idx++) {
                score += z[idx] * W[(long)idx * C + c];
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