```hypothesis
Propose label-fm: a Factorization Machine with k=8 latent factors. Ordinal features are z-scored continuous; categorical features use learned embeddings (one per training category plus an unseen bucket). Pairwise interactions are modeled via low-rank dot products, adding nonlinearity beyond label-linear while keeping inference at O(d*k) ~ 112 FLOPs/item. Trained with Adam (lr=0.01, L2=1e-4, batch=256, epochs=20) on all training data after tuning on the last 20%. If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-linear (719 Ir/item), the hypothesis fails.
```

```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Encodes ordinal as z-scored continuous, categorical as one-hot with embeddings.
FM: w0 + sum_j w_j x_j + 0.5 * sum_f ( (sum_j v_jf x_j)^2 - sum_j (v_jf x_j)^2 )
k=8, Adam lr=0.01, L2=1e-4, batch=256, epochs=20.
Weights format: magic 'FML1', k, d, types[d], then per feature:
  ordinal: mean, std, w, v[k]
  categorical: C (num train cats), then (w, v[k]) for c=0..C (C=unseen)
Finally w0."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 256, 20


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
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Determine feature info
    ordinal_idx = []
    cat_idx = []
    cat_sizes = []
    ord_mean = []
    ord_std = []
    for j, t in enumerate(types):
        if t == "ordinal":
            ordinal_idx.append(j)
            col = X[:, j].astype(np.float64)
            mu, sd = col.mean(), col.std()
            if sd == 0:
                sd = 1.0
            ord_mean.append(mu)
            ord_std.append(sd)
        else:
            cat_idx.append(j)
            vals = np.unique(X[:, j])
            # unseen (255) will be mapped to index len(vals)
            cat_sizes.append(len(vals))

    n_ord = len(ordinal_idx)
    n_cat = len(cat_idx)

    # Initialize parameters
    w0 = np.float32(0.0)
    # ordinal: w_ord[n_ord], v_ord[n_ord, K]
    w_ord = rng.normal(0, 0.01, n_ord).astype(np.float32)
    v_ord = rng.normal(0, 0.01, (n_ord, K)).astype(np.float32)
    # categorical: list of (w_cat[C_j+1], v_cat[C_j+1, K])
    w_cat = []
    v_cat = []
    for sz in cat_sizes:
        w_cat.append(rng.normal(0, 0.01, sz + 1).astype(np.float32))
        v_cat.append(rng.normal(0, 0.01, (sz + 1, K)).astype(np.float32))

    # Adam state
    params = [w0, w_ord, v_ord] + [p for pair in zip(w_cat, v_cat) for p in pair]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def forward(batch_x):
        # batch_x: (B, d) uint8
        B = batch_x.shape[0]
        linear = np.full(B, w0, dtype=np.float32)
        sum_v = np.zeros((B, K), dtype=np.float32)
        sum_v2 = np.zeros((B, K), dtype=np.float32)

        # ordinal
        for idx, j in enumerate(ordinal_idx):
            x = (batch_x[:, j].astype(np.float32) - ord_mean[idx]) / ord_std[idx]
            linear += w_ord[idx] * x
            for f in range(K):
                vf = v_ord[idx, f] * x
                sum_v[:, f] += vf
                sum_v2[:, f] += vf * vf

        # categorical
        for idx, j in enumerate(cat_idx):
            cats = batch_x[:, j]
            # map 255 -> C_j (last index)
            Cj = cat_sizes[idx]
            mapped = np.where(cats == 255, Cj, cats).astype(np.int32)
            linear += w_cat[idx][mapped]
            for f in range(K):
                vf = v_cat[idx][mapped, f]
                sum_v[:, f] += vf
                sum_v2[:, f] += vf * vf

        inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
        logits = linear + inter
        return logits

    n = X.shape[0]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            logits = forward(xb)
            probs = sigmoid(logits)
            grad_logits = (probs - yb).astype(np.float32) / len(yb)

            # gradients
            gw0 = np.float32(grad_logits.sum())
            gw_ord = np.zeros_like(w_ord)
            gv_ord = np.zeros_like(v_ord)
            gw_cat = [np.zeros_like(w) for w in w_cat]
            gv_cat = [np.zeros_like(v) for v in v_cat]

            # ordinal gradients
            for idx, j in enumerate(ordinal_idx):
                x = (xb[:, j].astype(np.float32) - ord_mean[idx]) / ord_std[idx]
                gw_ord[idx] = np.dot(grad_logits, x) + L2 * w_ord[idx]
                for f in range(K):
                    vf = v_ord[idx, f] * x
                    # d inter / d v_ord = grad_logits * (sum_v[:,f] - vf)
                    gv_ord[idx, f] = np.dot(grad_logits, sum_v[:, f] - vf) + L2 * v_ord[idx, f]

            # categorical gradients
            for idx, j in enumerate(cat_idx):
                cats = xb[:, j]
                Cj = cat_sizes[idx]
                mapped = np.where(cats == 255, Cj, cats).astype(np.int32)
                for c in range(Cj + 1):
                    mask = (mapped == c)
                    if not mask.any():
                        continue
                    gw_cat[idx][c] = grad_logits[mask].sum() + L2 * w_cat[idx][c]
                    for f in range(K):
                        vf = v_cat[idx][c, f]
                        gv_cat[idx][c, f] = np.dot(grad_logits[mask], sum_v[mask, f] - vf) + L2 * v_cat[idx][c, f]

            # Adam update
            grads = [gw0, gw_ord, gv_ord] + [g for pair in zip(gw_cat, gv_cat) for g in pair]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    # magic 'FML1' = 0x464D4C31
    out = bytearray()
    out += struct.pack("<I", 0x464D4C31)
    out += struct.pack("<I", K)
    out += struct.pack("<I", d)
    # feature types: 0=ordinal, 1=categorical
    for t in types:
        out += struct.pack("<B", 0 if t == "ordinal" else 1)
    # ordinal features
    for idx in range(n_ord):
        out += struct.pack("<f", ord_mean[idx])
        out += struct.pack("<f", ord_std[idx])
        out += struct.pack("<f", w_ord[idx])
        out += v_ord[idx].astype("<f4").tobytes()
    # categorical features
    for idx in range(n_cat):
        Cj = cat_sizes[idx]
        out += struct.pack("<I", Cj)
        out += w_cat[idx].astype("<f4").tobytes()
        out += v_cat[idx].astype("<f4").tobytes()
    # w0
    out += struct.pack("<f", w0)

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (raw feature bytes). Output: 1 byte class (0/1). */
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

    const unsigned char *ptr = wb;
    if (nw < 4) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = ptr[0] | ptr[1] << 8 | ptr[2] << 16 | ptr[3] << 24;
    if (magic != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    ptr += 4;

    auto read_u32 = [&]() {
        if (ptr + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); exit(3); }
        uint32_t v = ptr[0] | ptr[1] << 8 | ptr[2] << 16 | ptr[3] << 24;
        ptr += 4; return v;
    };
    auto read_f32 = [&]() {
        if (ptr + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); exit(3); }
        float v; memcpy(&v, ptr, 4); ptr += 4; return v;
    };
    auto read_f32_arr = [&](float *dst, int cnt) {
        if (ptr + 4 * cnt > wb + nw) { fprintf(stderr, "truncated weights\n"); exit(3); }
        memcpy(dst, ptr, 4 * cnt); ptr += 4 * cnt;
    };

    int K = read_u32();
    int d = read_u32();
    if (d != 14) { fprintf(stderr, "expected 14 features\n"); return 3; }

    unsigned char types[14];
    if (ptr + d > wb + nw) { fprintf(stderr, "truncated types\n"); exit(3); }
    memcpy(types, ptr, d); ptr += d;

    // ordinal params
    float *ord_mean = NULL, *ord_std = NULL, *w_ord = NULL, *v_ord = NULL;
    int n_ord = 0;
    for (int j = 0; j < d; j++) if (types[j] == 0) n_ord++;
    if (n_ord) {
        ord_mean = malloc(n_ord * sizeof(float));
        ord_std = malloc(n_ord * sizeof(float));
        w_ord = malloc(n_ord * sizeof(float));
        v_ord = malloc(n_ord * K * sizeof(float));
    }
    int ord_idx = 0;
    for (int j = 0; j < d; j++) {
        if (types[j] == 0) {
            ord_mean[ord_idx] = read_f32();
            ord_std[ord_idx] = read_f32();
            w_ord[ord_idx] = read_f32();
            read_f32_arr(v_ord + ord_idx * K, K);
            ord_idx++;
        }
    }

    // categorical params
    struct CatFeat { int C; float *w; float *v; };
    struct CatFeat *cats = malloc(d * sizeof(struct CatFeat));
    int n_cat = 0;
    for (int j = 0; j < d; j++) {
        if (types[j] == 1) {
            int C = read_u32();
            cats[n_cat].C = C;
            cats[n_cat].w = malloc((C + 1) * sizeof(float));
            cats[n_cat].v = malloc((C + 1) * K * sizeof(float));
            read_f32_arr(cats[n_cat].w, C + 1);
            read_f32_arr(cats[n_cat].v, (C + 1) * K);
            n_cat++;
        } else {
            cats[n_cat].C = -1;
        }
    }

    float w0 = read_f32();
    if (ptr != wb + nw) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    float *sum_v = malloc(K * sizeof(float));
    float *sum_v2 = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        memset(sum_v, 0, K * sizeof(float));
        memset(sum_v2, 0, K * sizeof(float));

        int cat_ptr = 0;
        for (int j = 0; j < d; j++) {
            if (types[j] == 0) { // ordinal
                float val = (xi[j] - ord_mean[cat_ptr]) / ord_std[cat_ptr];
                linear += w_ord[cat_ptr] * val;
                for (int f = 0; f < K; f++) {
                    float vf = v_ord[cat_ptr * K + f] * val;
                    sum_v[f] += vf;
                    sum_v2[f] += vf * vf;
                }
                cat_ptr++;
            } else { // categorical
                int C = cats[cat_ptr].C;
                int idx = (xi[j] == 255) ? C : xi[j];
                if (idx < 0 || idx > C) idx = C; // safety
                linear += cats[cat_ptr].w[idx];
                for (int f = 0; f < K; f++) {
                    float vf = cats[cat_ptr].v[idx * K + f];
                    sum_v[f] += vf;
                    sum_v2[f] += vf * vf;
                }
                cat_ptr++;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += sum_v[f] * sum_v[f] - sum_v2[f];
        inter *= 0.5f;
        float logit = linear + inter;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char cls = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }

    return 0;
}
```