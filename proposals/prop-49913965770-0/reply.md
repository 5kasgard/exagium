```hypothesis
Family: label-temporal-logreg. Logistic regression on raw bytes plus first and second differences (189 features) captures the smooth sinusoidal structure; anomalies (spikes, level shifts, frequency changes) manifest as large derivatives. Beats label-linear by modeling local temporal coherence. Failure: dev accuracy not >1% above label-linear.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x544C4F47  # "TLOG"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):
    """X: (n, 64) uint8 -> (n, 189) float32: raw, diff1, diff2"""
    n = X.shape[0]
    feats = np.zeros((n, 189), dtype=np.float32)
    feats[:, :64] = X.astype(np.float32)
    # first differences (63)
    feats[:, 64:127] = (X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16)).astype(np.float32)
    # second differences (62)
    feats[:, 127:189] = (X[:, 2:].astype(np.int16) - 2*X[:, 1:-1].astype(np.int16) + X[:, :-2].astype(np.int16)).astype(np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    
    X = extract_features(X_raw)
    n, d = X.shape
    
    rng = np.random.default_rng(SEED)
    # Standardize features
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std
    
    # Logistic regression weights
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)
    
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    
    # Pack weights: magic, d, C, mean[d], std[d], W[d][C], b[C]
    out = struct.pack("<3i", MAGIC, d, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 12 || hd[0] != 0x544C4F47) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d != 189) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 12 + 4L * d * 2 + 4L * d * C + 4L * C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    const float *mean = (const float *)(hd + 3);
    const float *std = mean + d;
    const float *W = std + d;
    const float *b = W + (long)d * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d);
    float *logits = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        
        // raw (64)
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // first diff (63)
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)((int)xi[j+1] - (int)xi[j]);
        // second diff (62)
        for (int j = 0; j < 62; j++) feat[127 + j] = (float)((int)xi[j+2] - 2*(int)xi[j+1] + (int)xi[j]);
        
        // standardize and compute logits
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int j = 0; j < d; j++) {
            float z = (feat[j] - mean[j]) / std[j];
            for (int c = 0; c < C; c++) logits[c] += z * W[(long)j * C + c];
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```