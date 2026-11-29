```hypothesis
Family: label-fm (factorization machine with per-field embeddings).
Reason: Adult has 8 categorical fields with many categories; pairwise interactions captured by low-rank embeddings improve over linear baseline while keeping inference fast (O(d*k) per item).
Failure: If dev accuracy <= 0.8524 (label-linear) or instructions/item exceed label-linear by >2x.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes ordinal features as z-scored scalars, categorical as one-hot with unseen=255.
FM: w0 + sum w_i x_i + 0.5 * sum_k ( (sum_i x_i v_ik)^2 - sum_i x_i^2 v_ik^2 ).
Embedding dim 8, Adam lr=1e-3, L2=1e-4, batch=128, epochs=30.
Weights format: magic 0x464D4C31, num_fields, embed_dim, num_features,
per-field info (ordinal: mean,std,idx; categorical: num_cats, 256xuint16 map),
bias, linear_weights[num_features], embeddings[num_features*embed_dim]."""
import json, math, struct, sys

import numpy as np

EMBED_DIM = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 128, 30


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
    n, d = X.shape
    assert d == 14
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # Build feature mapping
    field_info = []          # list of dicts per field
    feature_index = 0
    cat_maps = []            # for categorical fields: array[256] of feature index
    ordinal_params = []      # for ordinal fields: (mean, std, feature_index)

    for j, t in enumerate(types):
        col = X[:, j]
        if t == "ordinal":
            mu = float(col.mean())
            sd = float(col.std()) or 1.0
            ordinal_params.append((mu, sd, feature_index))
            field_info.append(("ordinal", mu, sd, feature_index))
            feature_index += 1
        else:  # categorical
            # seen values in training (excluding 255 which is reserved for unseen)
            seen = np.unique(col[col != 255])
            num_cats = len(seen)
            # map each byte value to feature index
            fmap = np.full(256, num_cats, dtype=np.uint16)  # default -> unseen index
            fmap[seen] = np.arange(num_cats, dtype=np.uint16)
            fmap[255] = num_cats  # explicit unseen
            # global feature indices for this field
            base = feature_index
            field_indices = base + fmap  # shape (256,)
            cat_maps.append(field_indices)
            field_info.append(("categorical", num_cats, base, field_indices))
            feature_index += num_cats + 1  # +1 for unseen

    num_features = feature_index
    print(f"num_features={num_features}, embed_dim={EMBED_DIM}", file=sys.stderr)

    # Initialize parameters
    w0 = 0.0
    linear = np.zeros(num_features, dtype=np.float32)
    embed = rng.normal(0, 0.01, size=(num_features, EMBED_DIM)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Precompute scaled ordinal values for all examples
    X_scaled = np.zeros((n, d), dtype=np.float32)
    for j, t in enumerate(types):
        if t == "ordinal":
            mu, sd, _ = ordinal_params[j]
            X_scaled[:, j] = (X[:, j].astype(np.float32) - mu) / sd
        else:
            X_scaled[:, j] = X[:, j]  # keep as uint8 for categorical lookup

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_size = len(idx)
            # Accumulators
            g_w0 = 0.0
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(embed)

            for i in idx:
                # Get active features
                active_idx = []
                active_val = []
                for j, t in enumerate(types):
                    if t == "ordinal":
                        _, _, fidx = ordinal_params[j]
                        val = X_scaled[i, j]
                        active_idx.append(fidx)
                        active_val.append(val)
                    else:
                        _, _, _, fmap = field_info[j]
                        byte_val = X_scaled[i, j]
                        fidx = fmap[byte_val]
                        active_idx.append(fidx)
                        active_val.append(1.0)

                # Forward pass
                active_idx = np.array(active_idx, dtype=np.int32)
                active_val = np.array(active_val, dtype=np.float32)
                lin_part = w0 + np.sum(active_val * linear[active_idx])
                # sum_v = sum_i x_i v_i
                sum_v = np.sum(active_val[:, None] * embed[active_idx], axis=0)  # (EMBED_DIM,)
                # sum_v_sq = sum_i x_i^2 v_i^2
                sum_v_sq = np.sum((active_val[:, None] ** 2) * (embed[active_idx] ** 2), axis=0)
                pair_part = 0.5 * np.sum(sum_v ** 2 - sum_v_sq)
                score = lin_part + pair_part
                p = 1.0 / (1.0 + np.exp(-score))
                g = p - y[i]  # derivative of BCE

                # Gradients
                g_w0 += g
                g_lin[active_idx] += g * active_val
                # embedding gradient: g * x_i * (sum_v - x_i * v_i)
                for idx_i, val_i in zip(active_idx, active_val):
                    g_emb[idx_i] += g * val_i * (sum_v - val_i * embed[idx_i])

            # Average over batch and add L2
            g_w0 /= batch_size
            g_lin /= batch_size
            g_emb /= batch_size
            g_lin += L2 * linear
            g_emb += L2 * embed

            # Adam update
            t += 1
            # bias
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            linear -= LR * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)
            # embed
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            embed -= LR * (m_emb / (1 - beta1 ** t)) / (np.sqrt(v_emb / (1 - beta2 ** t)) + eps)

        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1}/{EPOCHS}", file=sys.stderr)

    # Write weights.bin
    magic = 0x464D4C31  # 'FML1'
    num_fields = d
    embed_dim = EMBED_DIM
    header = struct.pack("<4i", magic, num_fields, embed_dim, num_features)
    field_bytes = bytearray()
    for info in field_info:
        if info[0] == "ordinal":
            _, mu, sd, fidx = info
            field_bytes += struct.pack("<BffI", 1, mu, sd, fidx)
        else:
            _, num_cats, base, fmap = info
            field_bytes += struct.pack("<BI", 0, num_cats)
            field_bytes += fmap.astype("<u2").tobytes()
    bias_bytes = struct.pack("<f", w0)
    linear_bytes = linear.astype("<f4").tobytes()
    embed_bytes = embed.astype("<f4").tobytes()
    out = header + field_bytes + bias_bytes + linear_bytes + embed_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label-fm family.
 * ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output record: 1 byte class (0 or 1). */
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

static uint32_t read_u32(const unsigned char *buf) {
    return (uint32_t)buf[0] | ((uint32_t)buf[1] << 8) | ((uint32_t)buf[2] << 16) | ((uint32_t)buf[3] << 24);
}
static int32_t read_i32(const unsigned char *buf) {
    return (int32_t)read_u32(buf);
}
static float read_float(const unsigned char *buf) {
    uint32_t u = read_u32(buf);
    float f; memcpy(&f, &u, 4); return f;
}
static uint16_t read_u16(const unsigned char *buf) {
    return (uint16_t)buf[0] | ((uint16_t)buf[1] << 8);
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = read_u32(buf + *pos);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

typedef struct {
    uint8_t is_ordinal;
    union {
        struct { float mean, std; int32_t fidx; } ord;
        struct { int32_t num_cats; uint16_t map[256]; } cat;
    };
} FieldInfo;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }

    const unsigned char *p = wbuf;
    uint32_t magic = read_u32(p); p += 4;
    if (magic != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t num_fields = read_i32(p); p += 4;
    int32_t embed_dim = read_i32(p); p += 4;
    int32_t num_features = read_i32(p); p += 4;
    if (num_fields != 14 || embed_dim <= 0 || embed_dim > 64 || num_features <= 0) {
        fprintf(stderr, "bad header values\n"); return 3;
    }

    FieldInfo *fields = calloc(num_fields, sizeof(FieldInfo));
    for (int j = 0; j < num_fields; j++) {
        uint8_t is_ord = *p++; fields[j].is_ordinal = is_ord;
        if (is_ord) {
            fields[j].ord.mean = read_float(p); p += 4;
            fields[j].ord.std = read_float(p); p += 4;
            fields[j].ord.fidx = read_i32(p); p += 4;
        } else {
            fields[j].cat.num_cats = read_i32(p); p += 4;
            for (int v = 0; v < 256; v++) {
                fields[j].cat.map[v] = read_u16(p); p += 2;
            }
        }
    }
    float bias = read_float(p); p += 4;
    float *linear = (float *)p; p += num_features * 4;
    float *embed = (float *)p; p += (long)num_features * embed_dim * 4;
    if (p != wbuf + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = calloc(embed_dim, sizeof(float));
    float *sum_v_sq = calloc(embed_dim, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)num_fields) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, num_fields); return 3; }

        float score = bias;
        memset(sum_v, 0, embed_dim * sizeof(float));
        memset(sum_v_sq, 0, embed_dim * sizeof(float));

        for (int j = 0; j < num_fields; j++) {
            if (fields[j].is_ordinal) {
                float val = (xi[j] - fields[j].ord.mean) / fields[j].ord.std;
                int idx = fields[j].ord.fidx;
                score += val * linear[idx];
                const float *v = embed + (long)idx * embed_dim;
                for (int d = 0; d < embed_dim; d++) {
                    float vd = v[d];
                    sum_v[d] += val * vd;
                    sum_v_sq[d] += val * val * vd * vd;
                }
            } else {
                int idx = fields[j].cat.map[xi[j]];
                float val = 1.0f;
                score += val * linear[idx];
                const float *v = embed + (long)idx * embed_dim;
                for (int d = 0; d < embed_dim; d++) {
                    float vd = v[d];
                    sum_v[d] += val * vd;
                    sum_v_sq[d] += val * val * vd * vd;
                }
            }
        }
        float pair = 0.0f;
        for (int d = 0; d < embed_dim; d++) {
            pair += sum_v[d] * sum_v[d] - sum_v_sq[d];
        }
        score += 0.5f * pair;
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }

    free(wbuf); free(x); free(fields); free(sum_v); free(sum_v_sq);
    return 0;
}
```