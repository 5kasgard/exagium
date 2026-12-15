```hypothesis
Family: label-fm (Factorization Machine). 
Why: Adult has strong pairwise interactions (education×occupation, marital-status×sex, capital-gain×hours) that linear models miss. FM learns a k-dimensional latent vector per feature value, capturing all pairwise interactions in O(k·d) time (d=14 fields). With k=8 it adds ~32k parameters (128 KiB) and ~112 mul-adds/item — cheaper than label-mlp16 (2325 Ir/item) while modelling interactions GBDT exploits. 
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 1500.
```
```python
"""Factorization Machine for tabular label tasks (fixed 14-byte items).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Encoding: each of 14 columns is a field; byte value 0..255 is feature index = field*256 + val.
Model: y = w0 + sum(w_i * x_i) + sum_{i<j} <v_i, v_j> x_i x_j  (x_i in {0,1} one-hot per field).
Exported weights (little-endian):
  magic 0x464D3100, d=14, k=8, C=2
  float32 w0, w[14*256], V[14*256][k], b2[C], W2[k][C]  (second layer for non-linearity)
Training: Adam on log-loss, epochs=min(50, ceil(300000/n)), batch=256, lr=1e-2, L2=1e-5 on V.
"""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 300000, 50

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
    d = X.shape[1]          # 14
    F = d * 256             # 3584 total features
    rng = np.random.default_rng(SEED)

    # Map each (field, value) to feature index
    feat_idx = X.astype(np.int32) + (np.arange(d, dtype=np.int32) * 256)  # [n, d]

    n = X.shape[0]
    # Parameters
    w0 = np.float32(0.0)
    w  = np.zeros(F, np.float32)
    V  = (rng.normal(0, 0.01, (F, K)) * np.sqrt(1.0 / K)).astype(np.float32)
    # Small MLP head on top of FM embedding (k -> C) for extra non-linearity
    W2 = (rng.normal(0, 0.01, (K, C)) * np.sqrt(2.0 / K)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [w, V, W2, b2]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sigmoid(x):
        x = x - x.max(axis=1, keepdims=True)
        p = np.exp(x)
        p /= p.sum(axis=1, keepdims=True)
        return p

    def forward(idx_batch):
        # idx_batch: [B, d]
        B = idx_batch.shape[0]
        # Linear term
        lin = w0 + w[idx_batch].sum(axis=1)  # [B]
        # FM interaction: 0.5 * ( (sum v_i)^2 - sum v_i^2 )
        V_batch = V[idx_batch]                # [B, d, K]
        sum_V = V_batch.sum(axis=1)           # [B, K]
        sum_V2 = (V_batch * V_batch).sum(axis=1)
        fm = 0.5 * ((sum_V * sum_V).sum(axis=1) - sum_V2.sum(axis=1))  # [B]
        # Embedding for MLP head
        emb = sum_V                           # [B, K]
        # MLP head (single linear layer)
        logits = emb @ W2 + b2                # [B, C]
        logits += (lin + fm)[:, None]
        return logits

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = feat_idx[idx]
            yb = y[idx]
            B = len(yb)

            # Forward
            Vb = V[xb]                 # [B, d, K]
            sum_V = Vb.sum(axis=1)     # [B, K]
            sum_V2 = (Vb * Vb).sum(axis=1)
            fm = 0.5 * ((sum_V * sum_V).sum(axis=1) - sum_V2.sum(axis=1))
            lin = w0 + w[xb].sum(axis=1)
            emb = sum_V
            logits = emb @ W2 + b2
            logits += (lin + fm)[:, None]

            # Softmax + grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B  # [B, C]

            # Grads
            g_emb = probs @ W2.T                 # [B, K]
            g_W2 = emb.T @ probs                 # [K, C]
            g_b2 = probs.sum(axis=0)             # [C]

            # FM grads w.r.t sum_V
            g_sum_V = g_emb + (sum_V * (sum_V2.sum(axis=1, keepdims=True) - (sum_V * sum_V).sum(axis=1, keepdims=True)))  # Wait, need correct FM gradient
            # Actually: fm = 0.5 * (||sum_V||^2 - sum(||v_i||^2))
            # d fm / d sum_V = sum_V
            # d fm / d Vb = sum_V[:, None, :] - Vb
            g_sum_V = g_emb + sum_V  # [B, K]
            g_Vb = g_sum_V[:, None, :] - Vb  # [B, d, K]  (broadcast)

            # Linear grads
            g_lin = np.ones(B, np.float32)  # d(logits)/d(lin+fm) = 1
            g_w = np.zeros_like(w)
            np.add.at(g_w, xb.ravel(), np.repeat(g_lin, d))
            # g_w0 = g_lin.sum()

            # V grads
            g_V = np.zeros_like(V)
            np.add.at(g_V, xb.ravel(), g_Vb.reshape(-1, K))
            g_V += L2 * V

            # W2, b2 grads already have L2?
            g_W2 += L2 * W2

            grads = [g_w, g_V, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    # magic, d, k, C
    out = struct.pack("<4I", 0x464D3100, d, K, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine + linear head for label tasks: ./infer weights.bin in.rec N
 * Input: 14-byte records. Output: 1-byte class (argmax). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int F = d * 256;  // 3584
    size_t expected = 16 + 4 + 4L*F + 4L*F*K + 4L*K*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + F;
    const float *W2 = V + (long)F * K;
    const float *b2 = W2 + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float emb[8], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear term
        float lin = w0;
        // FM: accumulate sum_V and sum_V2
        float sum_V[8] = {0};
        float sum_V2 = 0.0f;
        for (int j = 0; j < d; j++) {
            int fid = j * 256 + xi[j];
            lin += w[fid];
            const float *v = V + (long)fid * K;
            for (int u = 0; u < K; u++) {
                float vu = v[u];
                sum_V[u] += vu;
                sum_V2 += vu * vu;
            }
        }
        float fm = 0.0f;
        for (int u = 0; u < K; u++) fm += sum_V[u] * sum_V[u];
        fm = 0.5f * (fm - sum_V2);

        // Embedding = sum_V
        for (int u = 0; u < K; u++) emb[u] = sum_V[u];

        // MLP head: logits = emb @ W2 + b2 + (lin + fm)
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int u = 0; u < K; u++) acc += emb[u] * W2[(long)u * C + c];
            logits[c] = acc + lin + fm;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```