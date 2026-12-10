```hypothesis
Family: label-fm (factorization machine with binary logit). 
Why: Captures pairwise feature interactions via low-rank embeddings, which are crucial for tabular data like Adult where combinations of categorical features (e.g., education+occupation) strongly predict income. Linear models miss these interactions; FMs add them with only O(d*K) extra parameters and O(d*K) inference cost. 
Failure signal: If dev accuracy <= 0.8524 (label-linear) or inference cost > 2x label-linear, the model does not justify its complexity.
```

```python
"""Factorization Machine for binary classification on fixed-size byte records.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: int32 magic 0x464D3231, d, K, C=1; float32 bias, W[d*256], V[d*256*K]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
K = 8                 # embedding dimension
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000      # total training samples (like label-linear)
MAX_EPOCHS = 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "This FM implementation expects binary classification (C=2)."
    
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    n = X.shape[0]
    
    rng = np.random.default_rng(SEED)
    
    # Parameters: bias (scalar), linear weights W[d, 256], latent V[d, 256, K]
    b = np.float32(0.0)
    W = rng.normal(0, 0.01, size=(d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)
    
    # Adam state
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d) uint8
            yb = y[idx]          # (B,) int64
            B = len(yb)
            
            # Forward: logits = b + sum_j W[j, xb[:,j]] + 0.5 * sum_f (S_f^2 - S2_f)
            linear = b + np.sum(W[np.arange(d), xb.T], axis=0)  # (B,)
            S = np.zeros((B, K), dtype=np.float32)
            S2 = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                v = V[j, xb[:, j], :]   # (B, K)
                S += v
                S2 += v * v
            interaction = 0.5 * np.sum(S * S - S2, axis=1)
            logits = linear + interaction
            
            # Sigmoid and loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = (p - yb) / B  # (B,)
            
            # Gradients
            db = np.sum(grad_logit)
            dW = np.zeros_like(W)
            dV = np.zeros_like(V)
            
            # Linear weight gradients
            for j in range(d):
                vals = xb[:, j]
                np.add.at(dW[j], vals, grad_logit)
            dW += 2 * L2 * W
            
            # Latent gradients: dV[j,v,f] = sum_{i: xb[i,j]=v} grad_logit[i] * (S[i,f] - V[j,v,f])
            for j in range(d):
                vals = xb[:, j]
                for f in range(K):
                    # For each embedding dimension, we need to scatter-add grad_logit * (S[:,f] - V[j, vals, f])
                    # We can loop over unique values in vals for efficiency, but d=14, B=64, K=8 -> small.
                    for v in range(256):
                        mask = (vals == v)
                        if np.any(mask):
                            dV[j, v, f] = np.sum(grad_logit[mask] * (S[mask, f] - V[j, v, f]))
            dV += 2 * L2 * V
            
            # Adam update
            t += 1
            # bias
            m_b = BETA1 * m_b + (1 - BETA1) * db
            v_b = BETA2 * v_b + (1 - BETA2) * (db * db)
            m_b_hat = m_b / (1 - BETA1 ** t)
            v_b_hat = v_b / (1 - BETA2 ** t)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + EPS)
            
            # W
            m_W = BETA1 * m_W + (1 - BETA1) * dW
            v_W = BETA2 * v_W + (1 - BETA2) * (dW * dW)
            m_W_hat = m_W / (1 - BETA1 ** t)
            v_W_hat = v_W / (1 - BETA2 ** t)
            W -= LR * m_W_hat / (np.sqrt(v_W_hat) + EPS)
            
            # V
            m_V = BETA1 * m_V + (1 - BETA1) * dV
            v_V = BETA2 * v_V + (1 - BETA2) * (dV * dV)
            m_V_hat = m_V / (1 - BETA1 ** t)
            v_V_hat = v_V / (1 - BETA2 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + EPS)
    
    # Write weights.bin
    magic = 0x464D3231  # "FM21"
    header = struct.pack("<4i", magic, d, K, 1)  # C=1 for binary logit
    # Order: bias, W (d*256), V (d*256*K) all as little-endian float32
    out = header
    out += np.array([b], dtype="<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary classification.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d from header). Output: one byte (0 or 1). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 1) { fprintf(stderr, "expected C=1 for binary logit\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    
    const float *bias = (const float *)(hd + 4);
    const float *W = bias + 1;
    const float *V = W + (long)d * 256;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = (float *)malloc(sizeof(float) * K);
    float *S2 = (float *)malloc(sizeof(float) * K);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        float logit = bias[0];
        memset(S, 0, sizeof(float) * K);
        memset(S2, 0, sizeof(float) * K);
        
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            logit += W[(long)j * 256 + v];
            const float *Vjv = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = Vjv[f];
                S[f] += val;
                S2[f] += val * val;
            }
        }
        for (int f = 0; f < K; f++) {
            logit += 0.5f * (S[f] * S[f] - S2[f]);
        }
        
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(S); free(S2);
    return 0;
}
```