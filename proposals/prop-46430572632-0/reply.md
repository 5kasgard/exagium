```hypothesis
Family: label-emb-linear (embedding + linear). Categorical columns get learned 4-d embeddings (256 entries each, including unseen=255), ordinal columns are z-scored. A single linear layer on the concatenated vector (≈38 dims) yields logits. This reduces the one-hot explosion of label-linear (≈2000 dims) while capturing category similarity, so it should exceed 0.8524 accuracy at similar or lower CPU cost (dot product of 38 floats vs 2000). If dev accuracy ≤ 0.8524 or Ir/item ≥ 1000, the idea fails.
```
```python
"""label-emb-linear: embedding + linear for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x4C424D45, uint32 d, uint32 E, uint32 C
  d feature descriptors: uint8 type (0=ordinal,1=categorical), uint8[3] pad,
      if ordinal: float32 mean, float32 std
  for each categorical feature in order: float32 emb[256][E]
  float32 W[C][D]  (D = n_cat*E + n_ord)
  float32 b[C]
"""
import json, math, struct, sys
import numpy as np

E = 4                 # embedding size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 20
MAGIC = 0x4C424D45    # 'LBME'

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

    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    n_cat, n_ord = len(cat_idx), len(ord_idx)
    D = n_cat * E + n_ord

    rng = np.random.default_rng(SEED)

    # ordinal normalization
    ord_mean = np.zeros(n_ord, np.float32)
    ord_std  = np.ones(n_ord, np.float32)
    for k, j in enumerate(ord_idx):
        v = X[:, j].astype(np.float32)
        ord_mean[k] = v.mean()
        ord_std[k]  = v.std() or 1.0

    # embeddings for categorical features: (n_cat, 256, E)
    emb = (rng.normal(0, 0.01, (n_cat, 256, E))).astype(np.float32)

    # linear layer
    W = (rng.normal(0, 0.01, (C, D))).astype(np.float32)
    b = np.zeros(C, np.float32)

    # Adam state
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)

    # precompute normalized ordinal features
    X_ord = ((X[:, ord_idx].astype(np.float32) - ord_mean) / ord_std)  # (n, n_ord)

    n = X.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_cat = X[idx][:, cat_idx]          # (b, n_cat) uint8
            x_ord = X_ord[idx]                  # (b, n_ord)
            yy = y[idx]

            # forward: concatenate embeddings + ordinal
            bsz = len(idx)
            x = np.empty((bsz, D), np.float32)
            for k in range(n_cat):
                x[:, k*E:(k+1)*E] = emb[k, x_cat[:, k]]
            if n_ord:
                x[:, n_cat*E:] = x_ord

            logits = x @ W.T + b                       # (b, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_logits = probs / bsz                  # (b, C)

            # gradients
            grad_W = grad_logits.T @ x + L2 * W        # (C, D)
            grad_b = grad_logits.sum(axis=0)           # (C,)
            grad_x = grad_logits @ W                   # (b, D)

            # embedding gradients
            grad_emb = np.zeros_like(emb)
            for k in range(n_cat):
                np.add.at(grad_emb[k], x_cat[:, k], grad_x[:, k*E:(k+1)*E])

            # Adam updates
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            for param, grad, m, v in [
                (emb, grad_emb, m_emb, v_emb),
                (W, grad_W, m_W, v_W),
                (b, grad_b, m_b, v_b)
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights
    out = bytearray()
    out += struct.pack("<4I", MAGIC, d, E, C)
    for t in types:
        if t == "ordinal":
            out += b'\x00\x00\x00\x00'  # type + pad
        else:
            out += b'\x01\x00\x00\x00'
    for k, j in enumerate(ord_idx):
        out += struct.pack("<ff", ord_mean[k], ord_std[k])
    for k in range(n_cat):
        out += emb[k].astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-emb-linear inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class index. */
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
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 16 || hd[0] != 0x4C424D45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad header\n"); return 3; }

    unsigned char *p = wb + 16;
    unsigned char *feat_type = malloc(d);
    float *ord_mean = NULL, *ord_std = NULL;
    int n_ord = 0, n_cat = 0;
    for (int j = 0; j < d; j++) {
        feat_type[j] = p[0];
        p += 4;
        if (feat_type[j] == 0) n_ord++;
        else n_cat++;
    }
    ord_mean = (float *)p; p += n_ord * 4;
    ord_std  = (float *)p; p += n_ord * 4;

    float *emb = (float *)p; p += n_cat * 256 * E * 4;
    float *W = (float *)p; p += C * (n_cat * E + n_ord) * 4;
    float *b = (float *)p;

    long expected = 16 + d * 4 + n_ord * 8 + n_cat * 256 * E * 4 + C * (n_cat * E + n_ord) * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *vec = malloc((n_cat * E + n_ord) * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int cat_ptr = 0, ord_ptr = 0, vec_ptr = 0;
        for (int j = 0; j < d; j++) {
            if (feat_type[j] == 1) { // categorical
                const float *e = emb + (cat_ptr * 256 + xi[j]) * E;
                for (int v = 0; v < E; v++) vec[vec_ptr++] = e[v];
                cat_ptr++;
            } else { // ordinal
                vec[vec_ptr++] = (xi[j] - ord_mean[ord_ptr]) / ord_std[ord_ptr];
                ord_ptr++;
            }
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *w = W + c * (n_cat * E + n_ord);
            for (int v = 0; v < n_cat * E + n_ord; v++) sum += vec[v] * w[v];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```