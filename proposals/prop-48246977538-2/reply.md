```hypothesis
Family: label-emb-mlp (embedding MLP). Learns a small embedding per categorical feature (dim=4), normalizes ordinal features, then applies a one-hidden-layer ReLU MLP (hidden=16). This reduces input dimensionality vs one-hot, captures feature interactions, and should exceed label-linear accuracy (0.8524) with similar inference cost (~1k Ir/item). Failure would be dev accuracy ≤0.8524 or inference cost >2× label-linear.
```
```python
"""label-emb-mlp: Embedding + one-hidden-layer MLP for tabular classification.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic 0x454D424D, d, E, H, C, types[d], embeddings[cat][256][E], ordinal_params[ord][2], W1[inp_dim][H], b1[H], W2[H][C], b2[C] (all float32 little-endian)."""
import json, math, struct, sys
import numpy as np

SEED = 1
E = 4          # embedding dimension per categorical feature
H = 16         # hidden layer size
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    cat_idx = [i for i,t in enumerate(types) if t == "categorical"]
    ord_idx = [i for i,t in enumerate(types) if t == "ordinal"]
    n_cat = len(cat_idx)
    n_ord = len(ord_idx)
    inp_dim = n_cat * E + n_ord

    # normalization for ordinal features (on full training data)
    ord_mean = X[:, ord_idx].mean(axis=0).astype(np.float32)
    ord_std  = X[:, ord_idx].std(axis=0).astype(np.float32)
    ord_std[ord_std == 0] = 1.0

    rng = np.random.default_rng(SEED)
    # embeddings: list of (256, E) for each categorical column in original order
    embeddings = []
    for j in range(d):
        if types[j] == "categorical":
            emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
            embeddings.append(emb)
        else:
            embeddings.append(None)

    # MLP weights
    W1 = rng.normal(0, math.sqrt(2.0 / inp_dim), (inp_dim, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            # build input batch (bs, inp_dim)
            inp = np.empty((bs, inp_dim), np.float32)
            col = 0
            for j in range(d):
                if types[j] == "categorical":
                    emb = embeddings[j]
                    inp[:, col:col+E] = emb[xb[:, j]]
                    col += E
                else:
                    # ordinal
                    k = ord_idx.index(j)
                    inp[:, col] = (xb[:, j].astype(np.float32) - ord_mean[k]) / ord_std[k]
                    col += 1

            # forward
            h = inp @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = probs / bs  # (bs, C)

            # backprop
            grad_W2 = h_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = inp.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            # update embeddings (only for categorical columns present in batch)
            # We need gradient w.r.t. embeddings: for each categorical column, scatter-add grad_h @ W1_cat_part
            # W1 is (inp_dim, H). The part for a given categorical column is a slice of rows.
            # We'll compute gradient for input layer: grad_inp = grad_h @ W1.T  (bs, inp_dim)
            grad_inp = grad_h @ W1.T  # (bs, inp_dim)
            col = 0
            for j in range(d):
                if types[j] == "categorical":
                    g_emb = grad_inp[:, col:col+E]  # (bs, E)
                    idxs = xb[:, j]
                    # scatter add
                    np.add.at(embeddings[j], idxs, g_emb)
                    # L2 regularization on embeddings
                    embeddings[j] -= LR * L2 * embeddings[j]
                    col += E
                else:
                    col += 1

    # write weights.bin
    magic = 0x454D424D
    types_arr = np.array([1 if t=="categorical" else 0 for t in types], dtype=np.uint8)
    # compute total size for validation
    total_floats = 0
    for j in range(d):
        if types[j] == "categorical":
            total_floats += 256 * E
    total_floats += n_ord * 2
    total_floats += inp_dim * H + H + H * C + C
    expected_bytes = 16 + d + 4 * total_floats

    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<5i", magic, d, E, H, C))
        f.write(types_arr.tobytes())
        for j in range(d):
            if types[j] == "categorical":
                f.write(embeddings[j].astype("<f4").tobytes())
        for k in range(n_ord):
            f.write(struct.pack("<2f", ord_mean[k], ord_std[k]))
        f.write(W1.astype("<f4").tobytes())
        f.write(b1.astype("<f4").tobytes())
        f.write(W2.astype("<f4").tobytes())
        f.write(b2.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```
```c
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output record: 1 byte (class index). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t*)wb;
    if (hd[0] != 0x454D424D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad header\n"); return 3; }
    const unsigned char *types = wb + 16;
    if (nw < 16 + d) { fprintf(stderr, "truncated weights\n"); return 3; }
    int n_cat = 0, n_ord = 0;
    for (int i=0;i<d;i++) if (types[i]) n_cat++; else n_ord++;
    int inp_dim = n_cat * E + n_ord;
    long expected = 16L + d + 4L*( (long)n_cat*256*E + (long)n_ord*2 + (long)inp_dim*H + H + (long)H*C + C );
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float*)(wb + 16 + d);
    // embeddings: for each categorical column in order, 256*E floats
    const float **emb = malloc(d * sizeof(float*));
    for (int j=0;j<d;j++) {
        if (types[j]) {
            emb[j] = p;
            p += 256 * E;
        } else emb[j] = NULL;
    }
    // ordinal params: mean, std per ordinal column in order
    const float *ord_mean = malloc(n_ord * sizeof(float));
    const float *ord_std  = malloc(n_ord * sizeof(float));
    for (int k=0;k<n_ord;k++) {
        ord_mean[k] = p[0]; ord_std[k] = p[1]; p += 2;
    }
    const float *W1 = p; p += (long)inp_dim * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inp_vec = malloc(inp_dim * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i=0;i<N;i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int col = 0, ord_ptr = 0;
        for (int j=0;j<d;j++) {
            if (types[j]) {
                const float *e = emb[j] + xi[j] * E;
                for (int u=0;u<E;u++) inp_vec[col++] = e[u];
            } else {
                float v = (xi[j] - ord_mean[ord_ptr]) / ord_std[ord_ptr];
                inp_vec[col++] = v;
                ord_ptr++;
            }
        }
        // hidden = ReLU(inp_vec @ W1 + b1)
        for (int u=0;u<H;u++) {
            float sum = b1[u];
            for (int v=0;v<inp_dim;v++) sum += inp_vec[v] * W1[(long)v * H + u];
            hidden[u] = sum > 0 ? sum : 0;
        }
        // logits = hidden @ W2 + b2
        for (int c=0;c<C;c++) {
            float sum = b2[c];
            for (int u=0;u<H;u++) sum += hidden[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c=1;c<C;c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```