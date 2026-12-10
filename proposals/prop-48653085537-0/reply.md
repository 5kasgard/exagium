```hypothesis
Family: label-localpoly. Adds pairwise products of spatially adjacent pixels (4-neighborhood) to linear features, capturing local stroke structure in 8x8 digits. 176 features (64 linear + 112 pairwise) trained with SGD logistic regression. Expects >0.97 dev accuracy at ~3x linear cost. Fails if dev accuracy ≤ label-linear (0.9613).
```
```python
"""label-localpoly: logistic regression on 64 pixels + 112 adjacent pairwise products (horizontal+vertical).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Exports weights for fast C inference."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.03
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x4C4C5031  # "LLP1"
NUM_FEAT = 176  # 64 linear + 56 horiz + 56 vert
INPUT_DIM = 64
NUM_CLASSES = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    lin = X.astype(np.float32) / 16.0
    horiz = np.zeros((n, 56), np.float32)
    idx = 0
    for r in range(8):
        for c in range(7):
            i1 = r * 8 + c
            i2 = r * 8 + c + 1
            horiz[:, idx] = lin[:, i1] * lin[:, i2]
            idx += 1
    vert = np.zeros((n, 56), np.float32)
    idx = 0
    for c in range(8):
        for r in range(7):
            i1 = r * 8 + c
            i2 = (r + 1) * 8 + c
            vert[:, idx] = lin[:, i1] * lin[:, i2]
            idx += 1
    return np.concatenate([lin, horiz, vert], axis=1)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == INPUT_DIM
    assert card["classes"] == NUM_CLASSES
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, INPUT_DIM)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]
    
    X = build_features(X_raw)
    
    means = X.mean(axis=0).astype(np.float32)
    stds = X.std(axis=0).astype(np.float32)
    stds[stds < 1e-8] = 1.0
    X = (X - means) / stds
    
    rng = np.random.default_rng(SEED)
    W = (rng.normal(0, 0.01, (NUM_FEAT, NUM_CLASSES))).astype(np.float32)
    b = np.zeros(NUM_CLASSES, np.float32)
    
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bsize = xb.shape[0]
            
            logits = xb @ W + b
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsize), yb] -= 1.0
            probs /= bsize
            
            gW = xb.T @ probs + L2 * W
            gb = probs.sum(axis=0)
            
            t += 1
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * (gW * gW)
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * (gb * gb)
            
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            
            W -= LR * mW_hat / (np.sqrt(vW_hat) + eps)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + eps)
    
    header = struct.pack("<4i", MAGIC, NUM_FEAT, NUM_CLASSES, INPUT_DIM)
    body = means.tobytes() + stds.tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-localpoly inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (8x8 pixels 0..16). Features: 64 linear + 56 horiz + 56 vert products.
 * Weights: magic, nf, nc, id, means[nf], stds[nf], W[nf*nc], b[nc] (all little-endian f32/i32). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x4C4C5031) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nf = hd[1], nc = hd[2], id = hd[3];
    if (nf != 176 || nc != 10 || id != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)nf * 4 * 2 + (long)nf * nc * 4 + (long)nc * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    float *means = (float *)(wb + 16);
    float *stds = means + nf;
    float *W = stds + nf;
    float *b = W + (long)nf * nc;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(nf * sizeof(float));
    float *scores = malloc(nc * sizeof(float));
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != id) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, id); return 3; }
        
        for (int j = 0; j < 64; j++) {
            feat[j] = xi[j] / 16.0f;
        }
        int fidx = 64;
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 7; c++) {
                int i1 = r * 8 + c;
                int i2 = r * 8 + c + 1;
                feat[fidx++] = feat[i1] * feat[i2];
            }
        }
        for (int c = 0; c < 8; c++) {
            for (int r = 0; r < 7; r++) {
                int i1 = r * 8 + c;
                int i2 = (r + 1) * 8 + c;
                feat[fidx++] = feat[i1] * feat[i2];
            }
        }
        for (int j = 0; j < nf; j++) {
            feat[j] = (feat[j] - means[j]) / stds[j];
        }
        for (int c = 0; c < nc; c++) scores[c] = b[c];
        for (int j = 0; j < nf; j++) {
            float fj = feat[j];
            const float *wj = W + (long)j * nc;
            for (int c = 0; c < nc; c++) scores[c] += fj * wj[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < nc; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```