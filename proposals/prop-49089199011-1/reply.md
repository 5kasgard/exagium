```hypothesis
Family: label-cnn1d (1D convolutional net over 16-byte context). Character-level LM benefits from local n-gram features of varying lengths; a CNN with multiple kernel sizes (1..8) captures these efficiently. Fixed 16-byte context makes global max-pooling exact and inference fast. If dev accuracy ≤ 0.5157 (label-kn) or instructions/item ≥ label-gbdt, the approach fails.
```

```python
"""label-cnn1d: 1D CNN with kernels 1..8, embedding, global max-pool, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weight format (little-endian):
  magic(0x434E4E31), d, E, F, K, C  (int32 each)
  emb[256*E] (float32)
  for k in 1..K: W_k[k*E*F], b_k[F] (float32)
  W_out[(K*F)*C], b_out[C] (float32)"""
import json, math, struct, sys, time

import numpy as np

# Hyperparameters (chosen on tuning split, then trained on all)
E = 32          # embedding dim
F = 64          # filters per kernel size
K = 8           # kernel sizes 1..8
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 12
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 0.02, (256, E))).astype(np.float32)
    Wk, bk = [], []
    for k in range(1, K+1):
        fan_in = k * E
        scale = math.sqrt(2.0 / fan_in)  # He init for ReLU
        Wk.append((rng.normal(0, scale, (fan_in, F))).astype(np.float32))
        bk.append(np.zeros(F, np.float32))
    fan_in = K * F
    W_out = (rng.normal(0, math.sqrt(2.0 / fan_in), (fan_in, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb] + [p for pair in zip(Wk, bk) for p in pair] + [W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute kernel sizes
    kernel_sizes = list(range(1, K+1))

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # ---- Forward ----
            # Embedding: (B, d, E)
            e_seq = emb[xb]                   # (B, d, E)
            pool_out = []                     # list of (B, F)
            pool_argmax = []                  # list of (B, F) indices for backprop
            for ki, k in enumerate(kernel_sizes):
                # Unfold: (B, d-k+1, k*E)
                unfold = np.lib.stride_tricks.sliding_window_view(e_seq, (k, E), axis=(1,2))
                unfold = unfold.reshape(B, d - k + 1, k * E)    # (B, T, kE)
                # Linear + bias
                pre = unfold @ Wk[ki] + bk[ki]                  # (B, T, F)
                # ReLU
                relu = np.maximum(pre, 0)
                # Global max pool over time
                max_vals = relu.max(axis=1)                     # (B, F)
                max_idx = relu.argmax(axis=1)                   # (B, F)
                pool_out.append(max_vals)
                pool_argmax.append(max_idx)
            # Concatenate pooled features
            feat = np.concatenate(pool_out, axis=1)             # (B, K*F)
            # Output linear
            logits = feat @ W_out + b_out                       # (B, C)
            # Softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
            epoch_loss += loss * B

            # ---- Backward ----
            # dlogits = probs; dlogits[range(B), yb] -= 1; / B
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Output linear
            dW_out = feat.T @ dlogits + L2 * W_out
            db_out = dlogits.sum(axis=0)
            dfeat = dlogits @ W_out.T                           # (B, K*F)

            # Split gradients per kernel
            grad_pool = np.split(dfeat, K, axis=1)              # list of (B, F)

            # Backprop through max pool and ReLU and linear for each kernel
            dWk = [np.zeros_like(Wk[i]) for i in range(K)]
            dbk = [np.zeros_like(bk[i]) for i in range(K)]
            de_seq = np.zeros_like(e_seq)                       # (B, d, E)

            for ki, k in enumerate(kernel_sizes):
                T = d - k + 1
                # Gradient from max pool: only max positions get gradient
                drelu = np.zeros((B, T, F), np.float32)
                for b in range(B):
                    for f in range(F):
                        t = pool_argmax[ki][b, f]
                        drelu[b, t, f] = grad_pool[ki][b, f]
                # ReLU backward
                dpre = drelu * (pre > 0)
                # Linear backward
                dWk[ki] = unfold.transpose(0, 2, 1).reshape(B, k*E, T) @ dpre
                dWk[ki] = dWk[ki].sum(axis=0) + L2 * Wk[ki]
                dbk[ki] = dpre.sum(axis=(0,1))
                # Unfold backward
                dunfold = dpre @ Wk[ki].T                       # (B, T, k*E)
                dunfold = dunfold.reshape(B, T, k, E)
                # Scatter-add back to e_seq
                for t in range(T):
                    de_seq[:, t:t+k, :] += dunfold[:, t, :, :]

            # Embedding backward
            demb = np.zeros_like(emb)
            np.add.at(demb, xb.ravel(), de_seq.reshape(-1, E))

            grads = [demb] + [g for pair in zip(dWk, dbk) for g in pair] + [dW_out, db_out]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # ---- Save weights ----
    out = struct.pack("<6i", 0x434E4E31, d, E, F, K, C)
    out += emb.astype("<f4").tobytes()
    for ki in range(K):
        out += Wk[ki].astype("<f4").tobytes()
        out += bk[ki].astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || K != 8 || C != 65 || E <= 0 || F <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected weight size
    long expected = 24
        + 256L * E
        + (1+2+3+4+5+6+7+8) * (long)E * F   // Wk
        + 8L * F                            // bk
        + 8L * F * C                        // W_out
        + C;                                // b_out
    if (nw != 4 + expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, 4+expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *Wk[8], *bk[8];
    const float *ptr = emb + 256 * E;
    for (int ki = 0; ki < 8; ki++) {
        int k = ki + 1;
        Wk[ki] = ptr; ptr += k * E * F;
        bk[ki] = ptr; ptr += F;
    }
    const float *W_out = ptr; ptr += 8 * F * C;
    const float *b_out = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Temporary buffers
    float *e_seq = malloc(d * E * sizeof(float));
    float *feat = malloc(8 * F * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    float *pre = malloc((d) * F * sizeof(float)); // max T = d
    float *drelu = malloc((d) * F * sizeof(float)); // not used in infer, but reuse for max pool

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *src = emb + xi[j] * E;
            memcpy(e_seq + j * E, src, E * sizeof(float));
        }

        // Convolution + ReLU + max pool for each kernel size
        int feat_idx = 0;
        for (int ki = 0; ki < 8; ki++) {
            int ks = ki + 1;
            int T = d - ks + 1;
            // Initialize max values to -inf
            for (int f = 0; f < F; f++) feat[feat_idx + f] = -FLT_MAX;
            // For each position
            for (int t = 0; t < T; t++) {
                // Compute pre-activation for all filters at this position
                for (int f = 0; f < F; f++) {
                    float sum = bk[ki][f];
                    for (int kk = 0; kk < ks; kk++) {
                        const float *e = e_seq + (t + kk) * E;
                        const float *w = Wk[ki] + (kk * E) * F + f;
                        for (int e_idx = 0; e_idx < E; e_idx++) {
                            sum += e[e_idx] * w[e_idx * F];
                        }
                    }
                    // ReLU
                    if (sum < 0) sum = 0;
                    // Max pool
                    if (sum > feat[feat_idx + f]) feat[feat_idx + f] = sum;
                }
            }
            feat_idx += F;
        }

        // Output linear
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int f = 0; f < 8 * F; f++) {
                sum += feat[f] * W_out[f * C + c];
            }
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(e_seq); free(feat); free(scores); free(pre); free(drelu);
    return 0;
}
```