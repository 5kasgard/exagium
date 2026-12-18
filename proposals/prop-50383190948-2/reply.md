```hypothesis
Family: label-diff-linear. Anomalies (spikes, level shifts, frequency changes) create distinctive signatures in first and second differences of the 64-sample windows. A linear model on [original, diff1, diff2, global stats] captures these temporal patterns better than per-position independent label-linear, with only ~194 features and ~600 FLOPs/item. If dev accuracy does not exceed label-linear, the hypothesis fails.
```
```python
"""label-diff-linear: linear model on original + first/second differences + global stats for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46464944  # 'DIFF'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, d) uint8
    n, d = X.shape
    Xf = X.astype(np.float32)
    feats = [Xf]
    feats.append(Xf[:, 1:] - Xf[:, :-1])  # d-1
    diff1 = Xf[:, 1:] - Xf[:, :-1]
    feats.append(diff1[:, 1:] - diff1[:, :-1])  # d-2
    mean = Xf.mean(axis=1, keepdims=True)
    std = Xf.std(axis=1, keepdims=True)
    mn = Xf.min(axis=1, keepdims=True)
    mx = Xf.max(axis=1, keepdims=True)
    rng = mx - mn
    feats.extend([mean, std, mn, mx, rng])
    return np.concatenate(feats, axis=1)  # (n, 3d+2)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n_feat = 3 * d + 2
    assert X.shape[1] == d
    assert C == 2
    n = X.shape[0]
    
    F = compute_features(X)  # (n, n_feat)
    
    # Standardize features
    mean = F.mean(axis=0)
    std = F.std(axis=0)
    std[std == 0] = 1.0
    F_norm = (F - mean) / std
    
    # Train logistic regression (softmax) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (n_feat, C)) * math.sqrt(6.0 / n_feat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = F_norm[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    # Precompute adjusted weights for inference: W_std = W / std, b_adj = b - mean @ W_std
    W_std = (W / std).astype(np.float32)
    b_adj = (b - mean @ W_std).astype(np.float32)
    
    # Save weights
    out = struct.pack("<4i", MAGIC, d, n_feat, C)
    out += W_std.tobytes()
    out += b_adj.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-diff-linear inference: ./infer weights.bin in.rec N */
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
    if (nw < 16 || hd[0] != 0x46464944) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_feat = hd[2], C = hd[3];
    if (C != 2 || n_feat != 3 * d + 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * n_feat * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W_std = (const float *)(hd + 4);
    const float *b_adj = W_std + (long)n_feat * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *score = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        // Compute features
        // Original d
        for (int j = 0; j < d; j++) feat[j] = (float)xi[j];
        // First diff d-1
        for (int j = 0; j < d - 1; j++) feat[d + j] = (float)xi[j+1] - (float)xi[j];
        // Second diff d-2
        for (int j = 0; j < d - 2; j++) {
            float d1 = (float)xi[j+1] - (float)xi[j];
            float d2 = (float)xi[j+2] - (float)xi[j+1];
            feat[d + (d-1) + j] = d2 - d1;
        }
        // Global stats
        float sum = 0, sum2 = 0, mn = 255, mx = 0;
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            sum += v; sum2 += v*v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        float mean = sum / d;
        float variance = sum2 / d - mean * mean;
        float std = variance > 0 ? sqrtf(variance) : 1.0f;
        int base = d + (d-1) + (d-2); // 3d-3
        feat[base++] = mean;
        feat[base++] = std;
        feat[base++] = mn;
        feat[base++] = mx;
        feat[base++] = mx - mn;
        
        // Compute scores
        for (int c = 0; c < C; c++) score[c] = b_adj[c];
        for (int f = 0; f < n_feat; f++) {
            float xf = feat[f];
            for (int c = 0; c < C; c++) {
                score[c] += xf * W_std[(long)f * C + c];
            }
        }
        
        unsigned char best = 0;
        if (score[1] > score[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```