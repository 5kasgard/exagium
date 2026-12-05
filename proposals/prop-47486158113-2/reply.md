```hypothesis
Family: label-emb (embedding-based MLP for tabular data). Ordinal features are z-scored scalars; each categorical feature gets a learned embedding vector (dim=8). Concatenated embeddings + ordinals feed a 2-layer MLP (64 ReLU units, then 2-class output). This replaces wasteful one-hot with dense embeddings, capturing category similarities with far fewer parameters than label-mlp16, and models interactions the linear model misses. Failure: dev accuracy <= 0.8524 (label-linear) or inference > 2x label-linear ns/item.
```

```python
"""label-emb: Embedding-based MLP for tabular label tasks.
Ordinal -> normalized scalar. Categorical -> learned embeddings (dim=8).
MLP: concat -> 64 ReLU -> 2 logits. Adam lr=1e-3, L2=1e-5, batch=256, epochs~30.
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic 0x454D424C ('L','B','M','E'), d, H=64, C=2, emb_dim=8
  ordinal_mean[d_ord], ordinal_std[d_ord] (float32)
  cat_emb[d_cat][256][emb_dim] (float32)  -- 255=unseen gets zero vec
  W1[input_dim][H], b1[H], W2[H][C], b2[C] (float32)
"""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 256
EMB_DIM = 8
HIDDEN = 64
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Separate ordinal and categorical columns
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    d_ord = len(ord_idx)
    d_cat = len(cat_idx)

    # Ordinal normalization stats (on training data)
    ord_mean = np.zeros(d_ord, dtype=np.float32)
    ord_std = np.ones(d_ord, dtype=np.float32)
    for i, j in enumerate(ord_idx):
        v = X_bytes[:, j].astype(np.float32)
        ord_mean[i] = v.mean()
        sd = v.std()
        ord_std[i] = sd if sd > 0 else 1.0

    # Categorical embeddings: [d_cat, 256, EMB_DIM]
    cat_emb = rng.normal(0, 0.01, size=(d_cat, 256, EMB_DIM)).astype(np.float32)
    # Unseen (255) gets zero vector
    cat_emb[:, 255, :] = 0.0

    # MLP weights
    input_dim = d_ord + d_cat * EMB_DIM
    W1 = rng.normal(0, math.sqrt(2.0 / input_dim), size=(input_dim, HIDDEN)).astype(np.float32)
    b1 = np.zeros(HIDDEN, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / HIDDEN), size=(HIDDEN, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [W1, b1, W2, b2]
    cat_emb_param = cat_emb  # separate for L2 on embeddings too
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    emb_state = [(np.zeros_like(cat_emb_param), np.zeros_like(cat_emb_param))]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]
            yy = y[idx]
            bs = len(idx)

            # Forward: build input features
            # Ordinal part
            ord_feat = np.empty((bs, d_ord), dtype=np.float32)
            for i, j in enumerate(ord_idx):
                ord_feat[:, i] = (xb[:, j].astype(np.float32) - ord_mean[i]) / ord_std[i]

            # Categorical embeddings
            cat_feat = np.empty((bs, d_cat * EMB_DIM), dtype=np.float32)
            for i, j in enumerate(cat_idx):
                cat_feat[:, i*EMB_DIM:(i+1)*EMB_DIM] = cat_emb[i, xb[:, j], :]

            z = np.concatenate([ord_feat, cat_feat], axis=1)  # [bs, input_dim]

            # MLP forward
            a1 = z @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yy] -= 1.0
            grad_logits = (probs / bs).astype(np.float32)  # [bs, C]

            # Backprop
            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h[a1 <= 0] = 0.0  # ReLU derivative
            grad_W1 = z.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)

            # Gradient w.r.t input z for embedding updates
            grad_z = grad_h @ W1.T  # [bs, input_dim]

            # Update MLP params (Adam)
            t += 1
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            # Update embeddings
            grad_emb = np.zeros_like(cat_emb_param)
            for i in range(d_cat):
                sl = slice(i*EMB_DIM, (i+1)*EMB_DIM)
                g = grad_z[:, sl]  # [bs, EMB_DIM]
                idx_cat = xb[:, cat_idx[i]]
                for b in range(bs):
                    grad_emb[i, idx_cat[b], :] += g[b]
            grad_emb += L2 * cat_emb_param
            # Unseen (255) gradient stays zero (or we can skip)
            grad_emb[:, 255, :] = 0.0

            m, v = emb_state[0]
            m *= 0.9; m += 0.1 * grad_emb
            v *= 0.999; v += 0.001 * grad_emb * grad_emb
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            cat_emb_param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            cat_emb_param[:, 255, :] = 0.0  # keep unseen zero

    # Pack weights
    # magic, d, H, C, emb_dim
    header = struct.pack("<5i", 0x454D424C, d, HIDDEN, C, EMB_DIM)
    out = bytearray()
    out += header
    out += ord_mean.astype("<f4").tobytes()
    out += ord_std.astype("<f4").tobytes()
    out += cat_emb_param.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (14 for adult). Output: 1 byte class index (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x454D424C, d, H=64, C=2, emb_dim=8
 *   float32 ord_mean[d_ord], ord_std[d_ord]
 *   float32 cat_emb[d_cat][256][emb_dim]
 *   float32 W1[input_dim][H], b1[H], W2[H][C], b2[C]
 * where d_ord + d_cat = d, input_dim = d_ord + d_cat*emb_dim.
 * Ordinal column indices (0-based): 0,2,4,10,11,12 (6 columns).
 * Categorical column indices: 1,3,5,6,7,8,9,13 (8 columns).
 */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], EMB_DIM = hd[4];
    if (d != 14 || H != 64 || C != 2 || EMB_DIM != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Fixed column types for adult (from card)
    static const int ord_idx[6] = {0, 2, 4, 10, 11, 12};
    static const int cat_idx[8] = {1, 3, 5, 6, 7, 8, 9, 13};
    const int d_ord = 6, d_cat = 8;
    const int input_dim = d_ord + d_cat * EMB_DIM; // 6 + 8*8 = 70

    // Expected weight size
    long expected = 20
        + 4L * d_ord * 2                    // ord_mean, ord_std
        + 4L * d_cat * 256 * EMB_DIM        // cat_emb
        + 4L * input_dim * H                // W1
        + 4L * H                            // b1
        + 4L * H * C                        // W2
        + 4L * C;                           // b2
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    float *p = (float *)(hd + 5);
    const float *ord_mean = p; p += d_ord;
    const float *ord_std = p; p += d_ord;
    const float *cat_emb = p; p += (long)d_cat * 256 * EMB_DIM;
    const float *W1 = p; p += (long)input_dim * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * input_dim);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build feature vector
        // Ordinal part
        for (int j = 0; j < d_ord; j++) {
            float v = (float)xi[ord_idx[j]];
            feat[j] = (v - ord_mean[j]) / ord_std[j];
        }
        // Categorical embeddings
        int offset = d_ord;
        for (int j = 0; j < d_cat; j++) {
            unsigned char cat_val = xi[cat_idx[j]];
            const float *emb = cat_emb + ((long)j * 256 + cat_val) * EMB_DIM;
            for (int e = 0; e < EMB_DIM; e++) {
                feat[offset + e] = emb[e];
            }
            offset += EMB_DIM;
        }

        // MLP: input -> hidden (ReLU)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < input_dim; f++) {
                sum += feat[f] * W1[(long)f * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Hidden -> output
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(feat); free(hidden); free(logits);
    free(wb); free(x);
    return 0;
}
```