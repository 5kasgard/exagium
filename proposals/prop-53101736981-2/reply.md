```hypothesis
Factorization Machine (label-fm) models all pairwise feature interactions via low-rank embeddings (K=16), capturing non-linearities that linear models miss while staying far cheaper than GBDT. The Adult task's 14 mixed-type features (ordinal quantile bins + categorical indices) benefit from explicit interaction modeling. Failure: if predictive signal requires high-order (>2) interactions or highly non-smooth ordinal effects that embeddings cannot capture with this capacity.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
FM with K latent factors captures pairwise interactions. Adam optimizer.
Exported as per-feature-value lookup tables: int32 magic 0x314C4D46, d, K, C; float32 w0, w[d][256], V[d][256][K]."""
import json, math, struct, sys

import numpy as np

K = 16
SEED, LR, L2_W, L2_V, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 1e-4, 256, 600000, 50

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
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))
    
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            bs = len(yb)
            
            linear = w0 + np.sum(w[np.arange(d), Xb.T], axis=0)
            V_gathered = V[np.arange(d), Xb.T].transpose(1, 0, 2)
            sum_V = np.sum(V_gathered, axis=1)
            sum_V2 = np.sum(V_gathered * V_gathered, axis=1)
            interaction = 0.5 * np.sum(sum_V * sum_V - sum_V2, axis=1)
            logits = linear + interaction
            probs = sigmoid(logits)
            
            grad = (probs - yb).astype(np.float32)
            
            g_w0 = np.mean(grad)
            g_w = np.zeros_like(w)
            for i in range(d):
                vals = Xb[:, i]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        g_w[i, v] = np.mean(grad[mask])
            g_V = np.zeros_like(V)
            for i in range(d):
                vals = Xb[:, i]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        diff = sum_V[mask] - V[i, v]
                        weighted = grad[mask][:, np.newaxis] * diff
                        g_V[i, v] = np.mean(weighted, axis=0)
            
            g_w += L2_W * w
            g_V += L2_V * V
            
            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= LR * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)
            
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= LR * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)
            
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= LR * (m_V / (1 - beta1**t)) / (np.sqrt(v_V / (1 - beta2**t)) + eps)
    
    out = struct.pack("<4i", 0x314C4D46, d, K, C)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class 0 or 1). */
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
    if (nw < 16 || hd[0] != 0x314C4D46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2 || K <= 0) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (long)d * 256;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_V2 = malloc(sizeof(float) * K);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        float logit = w0;
        for (int j = 0; j < d; j++)
            logit += w[(long)j * 256 + xi[j]];
        
        for (int f = 0; f < K; f++) {
            sum_V[f] = 0.0f;
            sum_V2[f] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            const float *vj = V + ((long)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float val = vj[f];
                sum_V[f] += val;
                sum_V2[f] += val * val;
            }
        }
        for (int f = 0; f < K; f++)
            logit += 0.5f * (sum_V[f] * sum_V[f] - sum_V2[f]);
        
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    
    free(sum_V);
    free(sum_V2);
    return 0;
}
```