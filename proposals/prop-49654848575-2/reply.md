```hypothesis
Family: label-mlp-emb (MLP with per-category embeddings).  
Why: The adult task mixes 6 ordinal and 8 categorical features. One-hot encoding (used by label-linear and label-mlp16) blows up input dimension; learned embeddings compress categorical information, allowing a wider hidden layer (32 units) within a similar parameter budget. This should capture non-linear interactions better than linear models and be faster than label-mlp16 at inference.  
Failure signal: dev accuracy ≤ 0.855 (below label-mlp16's 0.859) or inference cost > 2× label-linear.
```
```python
"""label-mlp-emb: MLP with embeddings for categorical features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic (int32) = 0x4D4C5031
  d (int32) = 14
  n_ord (int32), n_cat (int32), E (int32), H (int32), C (int32)
  types[14] (uint8): 0=ordinal, 1=categorical
  ord_mean[n_ord] (float32), ord_std[n_ord] (float32)
  cat_emb[n_cat][256][E] (float32)
  W1[D][H] (float32), b1[H] (float32)
  W2[H][C] (float32), b2[C] (float32)
where D = n_ord + n_cat * E.
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 4          # embedding size per categorical feature
H = 32         # hidden layer size
SEED = 1
LR = 3e-3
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    d = len(types)
    assert d == 14

    # Separate ordinal and categorical indices
    ord_idx = [i for i, t in enumerate(types) if t == "ordinal"]
    cat_idx = [i for i, t in enumerate(types) if t == "categorical"]
    n_ord = len(ord_idx)
    n_cat = len(cat_idx)
    D = n_ord + n_cat * E

    rng = np.random.default_rng(SEED)

    # Normalize ordinal features
    ord_mean = X_bytes[:, ord_idx].mean(axis=0).astype(np.float32)
    ord_std = X_bytes[:, ord_idx].std(axis=0).astype(np.float32)
    ord_std[ord_std == 0] = 1.0
    X_ord = ((X_bytes[:, ord_idx].astype(np.float32) - ord_mean) / ord_std).astype(np.float32)

    # Initialize categorical embeddings
    cat_emb = rng.normal(0, 1.0 / math.sqrt(E), size=(n_cat, 256, E)).astype(np.float32)

    # Build initial input matrix Z (n, D)
    n = X_bytes.shape[0]
    Z = np.zeros((n, D), dtype=np.float32)
    Z[:, :n_ord] = X_ord
    for ci, feat_idx in enumerate(cat_idx):
        Z[:, n_ord + ci*E : n_ord + (ci+1)*E] = cat_emb[ci, X_bytes[:, feat_idx]]

    # Initialize MLP weights
    W1 = rng.normal(0, math.sqrt(2.0 / D), size=(D, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [W1, b1, W2, b2]
    cat_emb_param = cat_emb  # we'll update this too
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    emb_state = [(np.zeros_like(cat_emb_param), np.zeros_like(cat_emb_param))]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z = Z[idx]          # (B, D)
            yy = y[idx]         # (B,)

            # Forward
            a = z @ W1 + b1     # (B, H)
            h = np.maximum(a, 0)
            logits = h @ W2 + b2  # (B, C)

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = probs / len(yy)   # (B, C)

            # Backprop
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T * (a > 0)  # (B, H)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)

            # Gradient for embeddings: only for categorical part of z
            # z[:, n_ord:] = embeddings lookup; we need to scatter gh @ W1.T[:, n_ord:] back to cat_emb
            gz = gh @ W1.T  # (B, D)
            gz_cat = gz[:, n_ord:]  # (B, n_cat*E)
            # Reshape to (B, n_cat, E)
            gz_cat = gz_cat.reshape(-1, n_cat, E)
            # Accumulate gradients per categorical feature
            grad_cat_emb = np.zeros_like(cat_emb_param)
            for ci in range(n_cat):
                feat_idx = cat_idx[ci]
                vals = X_bytes[idx, feat_idx]  # (B,)
                np.add.at(grad_cat_emb[ci], vals, gz_cat[:, ci, :])
            grad_cat_emb += L2 * cat_emb_param

            # Adam update for MLP params
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            # Adam update for embeddings
            m_emb, v_emb = emb_state[0]
            m_emb *= 0.9; m_emb += 0.1 * grad_cat_emb
            v_emb *= 0.999; v_emb += 0.001 * grad_cat_emb * grad_cat_emb
            m_hat_emb = m_emb / (1 - 0.9 ** t)
            v_hat_emb = v_emb / (1 - 0.999 ** t)
            cat_emb_param -= LR * m_hat_emb / (np.sqrt(v_hat_emb) + 1e-8)

            # Update Z for next batches (since embeddings changed)
            for ci, feat_idx in enumerate(cat_idx):
                Z[:, n_ord + ci*E : n_ord + (ci+1)*E] = cat_emb_param[ci, X_bytes[:, feat_idx]]

    # Pack weights
    # Header
    header = struct.pack("<6i", 0x4D4C5031, d, n_ord, n_cat, E, H, C)
    # Types array (14 bytes)
    type_bytes = bytes([0 if t == "ordinal" else 1 for t in types])
    # Ordinal stats
    ord_mean_bytes = ord_mean.astype("<f4").tobytes()
    ord_std_bytes = ord_std.astype("<f4").tobytes()
    # Categorical embeddings
    cat_emb_bytes = cat_emb_param.astype("<f4").tobytes()
    # MLP weights
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()

    out = header + type_bytes + ord_mean_bytes + ord_std_bytes + cat_emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-mlp-emb inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output record: 1 byte (class index). */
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
    if (nw < 28) { fprintf(stderr, "weights too small\n"); return 3; }

    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x4D4C5031) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1];
    int n_ord = hdr[2];
    int n_cat = hdr[3];
    int E = hdr[4];
    int H = hdr[5];
    int C = hdr[6];
    if (d != 14 || C != 2 || n_ord + n_cat != 14 || E <= 0 || H <= 0) {
        fprintf(stderr, "bad header values\n"); return 3;
    }

    unsigned char *types = wb + 28;
    float *ptr = (float *)(types + 14);

    float *ord_mean = ptr; ptr += n_ord;
    float *ord_std  = ptr; ptr += n_ord;
    float *cat_emb  = ptr; ptr += (long)n_cat * 256 * E;
    float *W1 = ptr; ptr += (long)(n_ord + n_cat * E) * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += (long)H * C;
    float *b2 = ptr; ptr += C;

    // Validate total size
    long expected = 28 + 14 +
        (long)n_ord * 4 * 2 +
        (long)n_cat * 256 * E * 4 +
        (long)(n_ord + n_cat * E) * H * 4 +
        (long)H * 4 +
        (long)H * C * 4 +
        (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build input vector into hidden (reuse as input buffer of size D)
        float *input = hidden; // size H >= D? Not necessarily. Allocate separate.
        // We'll use a local array on stack for D (max 14*4=56, but D = n_ord + n_cat*E <= 14*E? Actually E=4, n_cat=8 -> D=6+32=38). H=32, so D > H. Need separate buffer.
        // Let's allocate a buffer for D.
    }

    // Rework: allocate input buffer of size D.
    int D = n_ord + n_cat * E;
    float *input = malloc(sizeof(float) * D);
    if (!input || !hidden || !scores) { fprintf(stderr, "malloc failed\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Ordinal features
        for (int j = 0, o = 0; j < d; j++) {
            if (types[j] == 0) {
                float val = (float)xi[j];
                input[o++] = (val - ord_mean[o-1]) / ord_std[o-1];
            }
        }
        // Categorical features
        for (int j = 0, c = 0; j < d; j++) {
            if (types[j] == 1) {
                const float *emb = cat_emb + (long)c * 256 * E + (long)xi[j] * E;
                for (int e = 0; e < E; e++) input[n_ord + c*E + e] = emb[e];
                c++;
            }
        }

        // Hidden layer: input (D) * W1 (D x H) + b1
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < D; j++) sum += input[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f; // ReLU
        }

        // Output layer: hidden (H) * W2 (H x C) + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }

    free(input); free(hidden); free(scores);
    return 0;
}
```