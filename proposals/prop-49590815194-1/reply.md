```hypothesis
Family: label-cnn (1D CNN with multi-width filters over character embeddings).  
Why: Character-level language modeling benefits from capturing n-grams of varying lengths; a CNN with filters of widths 2–5 learns distributed n-gram features with parameter sharing, which can generalize better than exact-count Kneser-Ney on 24k training sequences. The model is small (≈50k params) and inference is fast (embedding lookup + a few convolutions + max-pool + dense).  
Failure signal: dev accuracy ≤ 0.515 (does not beat label-kn) or Ir/item > 50000 (too slow).
```

```python
"""label-cnn: 1D CNN over character embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Embedding(65, E) -> Conv1d(filter_sizes=[2,3,4,5], F filters each, ReLU) -> GlobalMaxPool -> Dense(C).
Deterministic (seed 1), Adam lr=1e-3, L2=1e-5, batch=64, epochs=30."""
import json, math, struct, sys

import numpy as np

E = 32
F = 64
FILTER_SIZES = [2, 3, 4, 5]
BATCH = 64
LR = 1e-3
L2 = 1e-5
EPOCHS = 30
SEED = 1

MAGIC = 0x434E4E31  # 'CNN1' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,) int
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]  # 16
    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.normal(0, 1/math.sqrt(E), (65, E))).astype(np.float32)
    conv_W = []
    conv_b = []
    for k in FILTER_SIZES:
        fan_in = k * E
        W = (rng.normal(0, math.sqrt(2.0 / fan_in), (F, k, E))).astype(np.float32)
        b = np.zeros(F, np.float32)
        conv_W.append(W)
        conv_b.append(b)
    total_filters = F * len(FILTER_SIZES)
    W_dense = (rng.normal(0, math.sqrt(2.0 / total_filters), (total_filters, C))).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [emb] + [p for pair in zip(conv_W, conv_b) for p in pair] + [W_dense, b_dense]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding
            x_emb = emb[xb]                      # (B, d, E)
            pooled_list = []
            for ki, k in enumerate(FILTER_SIZES):
                W = conv_W[ki]
                b = conv_b[ki]
                out_len = d - k + 1
                conv_out = np.zeros((B, out_len, F), np.float32)
                for pos in range(out_len):
                    window = x_emb[:, pos:pos+k, :].reshape(B, -1)   # (B, k*E)
                    conv_out[:, pos, :] = window @ W.reshape(F, -1).T + b
                # ReLU
                np.maximum(conv_out, 0, out=conv_out)
                # Global max pool
                pooled = conv_out.max(axis=1)      # (B, F)
                pooled_list.append(pooled)
            feat = np.concatenate(pooled_list, axis=1)   # (B, total_filters)
            logits = feat @ W_dense + b_dense            # (B, C)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, yb)   # (B, C)

            # Backward
            grad_W_dense = feat.T @ grad_logits + L2 * W_dense
            grad_b_dense = grad_logits.sum(axis=0)
            grad_feat = grad_logits @ W_dense.T               # (B, total_filters)

            # Split grad_feat per filter size
            grad_pooled = []
            off = 0
            for _ in FILTER_SIZES:
                grad_pooled.append(grad_feat[:, off:off+F])
                off += F

            grad_conv_W = []
            grad_conv_b = []
            grad_x_emb = np.zeros_like(x_emb)
            for ki, k in enumerate(FILTER_SIZES):
                W = conv_W[ki]
                gp = grad_pooled[ki]          # (B, F)
                out_len = d - k + 1
                # Gradient through max-pool: route to argmax positions
                # We need to know where the max was; recompute conv_out to get argmax.
                conv_out = np.zeros((B, out_len, F), np.float32)
                for pos in range(out_len):
                    window = x_emb[:, pos:pos+k, :].reshape(B, -1)
                    conv_out[:, pos, :] = window @ W.reshape(F, -1).T + conv_b[ki]
                np.maximum(conv_out, 0, out=conv_out)
                argmax_pos = conv_out.argmax(axis=1)   # (B, F)
                # Build gradient for conv_out
                grad_conv_out = np.zeros_like(conv_out)
                for b_idx in range(B):
                    for f_idx in range(F):
                        grad_conv_out[b_idx, argmax_pos[b_idx, f_idx], f_idx] = gp[b_idx, f_idx]
                # Gradient through ReLU
                grad_conv_out[conv_out <= 0] = 0.0
                # Gradient for W and b
                grad_W_ki = np.zeros_like(W)
                grad_b_ki = np.zeros_like(conv_b[ki])
                for pos in range(out_len):
                    window = x_emb[:, pos:pos+k, :].reshape(B, -1)   # (B, k*E)
                    g = grad_conv_out[:, pos, :]                     # (B, F)
                    grad_W_ki += g.T @ window                        # (F, k*E)
                    grad_b_ki += g.sum(axis=0)
                    # Gradient to x_emb
                    grad_x_emb[:, pos:pos+k, :] += (g @ W.reshape(F, -1)).reshape(B, k, E)
                grad_W_ki = grad_W_ki.reshape(F, k, E) + L2 * W
                grad_conv_W.append(grad_W_ki)
                grad_conv_b.append(grad_b_ki)

            # Gradient for embedding
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb.ravel(), grad_x_emb.ravel())

            # Assemble grads in same order as params
            grads = [grad_emb]
            for gi in range(len(FILTER_SIZES)):
                grads.append(grad_conv_W[gi])
                grads.append(grad_conv_b[gi])
            grads.append(grad_W_dense)
            grads.append(grad_b_dense)

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # header: magic, d, E, F, num_filter_sizes, filter_sizes..., C
    header = struct.pack("<iiiii", MAGIC, d, E, F, len(FILTER_SIZES))
    for k in FILTER_SIZES:
        header += struct.pack("<i", k)
    header += struct.pack("<i", C)
    # data: emb, then for each filter size: W (F,k,E), b (F), then W_dense, b_dense
    data = emb.astype("<f4").tobytes()
    for ki in range(len(FILTER_SIZES)):
        data += conv_W[ki].astype("<f4").tobytes()
        data += conv_b[ki].astype("<f4").tobytes()
    data += W_dense.astype("<f4").tobytes()
    data += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + data)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index). */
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
    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    int d = hd[1], E = hd[2], F = hd[3], n_fs = hd[4];
    int filter_sizes[8];
    for (int i = 0; i < n_fs; i++) filter_sizes[i] = hd[5 + i];
    int C = hd[5 + n_fs];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Pointers into weight blob
    float *p = (float *)(hd + 5 + n_fs + 1);
    float *emb = p; p += 65 * E;
    float *conv_W[8], *conv_b[8];
    for (int i = 0; i < n_fs; i++) {
        int k = filter_sizes[i];
        conv_W[i] = p; p += F * k * E;
        conv_b[i] = p; p += F;
    }
    int total_filters = F * n_fs;
    float *W_dense = p; p += total_filters * C;
    float *b_dense = p; p += C;
    // Validate size
    if ((unsigned char *)p != wb + nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(16 * E * sizeof(float));
    float *conv_out = malloc(16 * F * sizeof(float)); // max out_len=15
    float *feat = malloc(total_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int pos = 0; pos < 16; pos++) {
            const float *e = emb + xi[pos] * E;
            memcpy(x_emb + pos * E, e, E * sizeof(float));
        }

        // Convolutions + ReLU + GlobalMaxPool
        int feat_idx = 0;
        for (int fi = 0; fi < n_fs; fi++) {
            int k = filter_sizes[fi];
            int out_len = 16 - k + 1;
            float *W = conv_W[fi];
            float *b = conv_b[fi];
            // Initialize max-pool buffer with -inf
            for (int f = 0; f < F; f++) feat[feat_idx + f] = -INFINITY;
            for (int pos = 0; pos < out_len; pos++) {
                for (int f = 0; f < F; f++) {
                    float sum = b[f];
                    const float *w = W + f * k * E;
                    for (int kk = 0; kk < k; kk++) {
                        const float *xp = x_emb + (pos + kk) * E;
                        for (int e = 0; e < E; e++) sum += xp[e] * w[kk * E + e];
                    }
                    if (sum < 0) sum = 0; // ReLU
                    if (sum > feat[feat_idx + f]) feat[feat_idx + f] = sum;
                }
            }
            feat_idx += F;
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < total_filters; f++) sum += feat[f] * W_dense[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```