```hypothesis
Family: label-emb-mlp (entity embedding MLP). Categorical features get small learned embeddings (dim 4), ordinal features are z-scored, then a single ReLU hidden layer (8 units) predicts the class. This captures feature interactions better than linear models while staying tiny: ~2k parameters, so inference should be faster than label-mlp16. If dev accuracy does not exceed label-linear (0.8524) or instructions/item exceed label-mlp16 (2325), the approach fails.
```

```python
"""label-emb-mlp: Entity embedding MLP for tabular classification.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), stdlib+numpy only, single thread.
Encoding: ordinal -> z-score; categorical -> learned embedding (dim E) with a shared unseen vector.
Architecture: concatenated embeddings + ordinals -> ReLU hidden layer (H) -> linear output (C).
Adam lr=1e-2, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x454D424D, d, n_ord, n_cat, E, H, C, d feature-type bytes (0=ord,1=cat),
then per feature: ordinal->mean,std (float32); cat->int16 map[256], int32 K, float32 embed[(K+1)*E],
then MLP: W1[D*H], b1[H], W2[H*C], b2[C] (all float32, row-major)."""
import json, math, struct, sys

import numpy as np

E = 4          # embedding dimension
H = 8          # hidden units
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x454D424D  # 'EMBM'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    C = card["classes"]

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # --- Build feature specs ---
    ordinal_params = [None] * d
    cat_features = [None] * d
    n_ord = n_cat = 0

    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std()
            if sd == 0:
                sd = 1.0
            ordinal_params[j] = (float(mu), float(sd))
            n_ord += 1
        else:
            observed = np.unique(X[:, j])
            observed = observed[observed != 255]          # 255 = unseen
            K = len(observed)
            mp = np.full(256, K, dtype=np.int16)
            for idx, val in enumerate(observed):
                mp[val] = idx
            embed = rng.normal(0, 0.01, size=(K + 1, E)).astype(np.float32)
            cat_features[j] = {"map": mp, "K": K, "embed": embed}
            n_cat += 1

    D = n_ord + n_cat * E

    # --- Model parameters (list of arrays) ---
    params = []
    embed_param_idx = []          # which param index corresponds to each cat feature
    for j in range(d):
        if cat_features[j] is not None:
            embed_param_idx.append(len(params))
            params.append(cat_features[j]["embed"])
    params.append(np.zeros((D, H), np.float32))   # W1
    params.append(np.zeros(H, np.float32))        # b1
    params.append(np.zeros((H, C), np.float32))   # W2
    params.append(np.zeros(C, np.float32))        # b2

    # Xavier init for MLP
    rng.uniform(-1, 1, params[-4].shape, out=params[-4])
    params[-4] *= math.sqrt(6.0 / D)
    rng.uniform(-1, 1, params[-2].shape, out=params[-2])
    params[-2] *= math.sqrt(6.0 / H)

    # Adam state
    m_list = [np.zeros_like(p) for p in params]
    v_list = [np.zeros_like(p) for p in params]
    grads = [np.zeros_like(p) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(idx)

            # --- Forward: build input matrix Z ---
            Z = np.empty((bs, D), np.float32)
            col = 0
            for j in range(d):
                if ordinal_params[j] is not None:
                    mu, sd = ordinal_params[j]
                    Z[:, col] = (xb[:, j].astype(np.float32) - mu) / sd
                    col += 1
                else:
                    cf = cat_features[j]
                    rows = cf["map"][xb[:, j]]
                    Z[:, col:col + E] = cf["embed"][rows]
                    col += E

            # MLP forward
            hidden = Z @ params[-4] + params[-3]          # W1, b1
            np.maximum(hidden, 0, out=hidden)             # ReLU
            logits = hidden @ params[-2] + params[-1]      # W2, b2

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(bs), yb] -= 1.0
            dlogits /= bs

            # Gradients for W2, b2
            grads[-2][:] = hidden.T @ dlogits + L2 * params[-2]   # W2
            grads[-1][:] = dlogits.sum(axis=0)                     # b2

            # Gradient for hidden
            dhidden = dlogits @ params[-2].T
            dhidden[hidden <= 0] = 0

            # Gradients for W1, b1
            grads[-4][:] = Z.T @ dhidden + L2 * params[-4]        # W1
            grads[-3][:] = dhidden.sum(axis=0)                     # b1

            # Gradient for Z
            dZ = dhidden @ params[-4].T

            # Scatter dZ to embedding gradients
            for g in grads[:-4]:
                g.fill(0)
            col = 0
            cat_idx = 0
            for j in range(d):
                if ordinal_params[j] is not None:
                    col += 1
                else:
                    pidx = embed_param_idx[cat_idx]
                    rows = cat_features[j]["map"][xb[:, j]]
                    np.add.at(grads[pidx], rows, dZ[:, col:col + E])
                    col += E
                    cat_idx += 1

            # --- Adam update ---
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = m_list[i], v_list[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # --- Write weights ---
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<I", MAGIC))
        f.write(struct.pack("<iiiiii", d, n_ord, n_cat, E, H, C))
        # feature types
        ft = bytearray(d)
        for j, t in enumerate(types):
            ft[j] = 0 if t == "ordinal" else 1
        f.write(ft)
        # per feature
        for j in range(d):
            if ordinal_params[j] is not None:
                mu, sd = ordinal_params[j]
                f.write(struct.pack("<ff", mu, sd))
            else:
                cf = cat_features[j]
                f.write(cf["map"].astype("<i2").tobytes())
                f.write(struct.pack("<i", cf["K"]))
                f.write(cf["embed"].astype("<f4").tobytes())
        # MLP
        for p in params[-4:]:
            f.write(p.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```

```c
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index. */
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
    unsigned char *p = wb;

    if (nw < 28) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = *(uint32_t *)p; p += 4;
    if (magic != 0x454D424D) { fprintf(stderr, "bad magic\n"); return 3; }

    int32_t d = *(int32_t *)p; p += 4;
    int32_t n_ord = *(int32_t *)p; p += 4;
    int32_t n_cat = *(int32_t *)p; p += 4;
    int32_t E = *(int32_t *)p; p += 4;
    int32_t H = *(int32_t *)p; p += 4;
    int32_t C = *(int32_t *)p; p += 4;

    if (C < 1 || C > 256 || H < 0 || E < 1 || d != 14) { fprintf(stderr, "bad header dims\n"); return 3; }

    unsigned char *feature_types = p; p += d;

    float *ord_mean = calloc(d, sizeof(float));
    float *ord_std = calloc(d, sizeof(float));
    int16_t **cat_map = calloc(d, sizeof(int16_t *));
    int *cat_K = calloc(d, sizeof(int));
    float **cat_embed = calloc(d, sizeof(float *));

    for (int j = 0; j < d; j++) {
        if (feature_types[j] == 0) { /* ordinal */
            ord_mean[j] = *(float *)p; p += 4;
            ord_std[j] = *(float *)p; p += 4;
        } else { /* categorical */
            cat_map[j] = (int16_t *)p; p += 256 * 2;
            cat_K[j] = *(int32_t *)p; p += 4;
            int K = cat_K[j];
            cat_embed[j] = (float *)p; p += (K + 1) * E * 4;
        }
    }

    int D = n_ord + n_cat * E;
    float *W1 = (float *)p; p += D * H * 4;
    float *b1 = (float *)p; p += H * 4;
    float *W2 = (float *)p; p += H * C * 4;
    float *b2 = (float *)p; p += C * 4;

    if (p != wb + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *xb = N ? slurp(argv[2], &nx) : NULL;
    float *input = malloc(D * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *output = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xb, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int col = 0;
        for (int j = 0; j < d; j++) {
            if (feature_types[j] == 0) {
                input[col++] = (xi[j] - ord_mean[j]) / ord_std[j];
            } else {
                int idx = cat_map[j][xi[j]];
                if (idx > cat_K[j]) idx = cat_K[j];
                float *emb = cat_embed[j] + idx * E;
                for (int e = 0; e < E; e++) input[col++] = emb[e];
            }
        }

        /* hidden = ReLU(input * W1 + b1) */
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int ii = 0; ii < D; ii++) sum += input[ii] * W1[ii * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }

        /* output = hidden * W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            output[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (output[c] > output[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```