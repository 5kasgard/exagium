```hypothesis
Handcrafted local statistical features (8 non-overlapping windows × mean/std/min/max = 32 features) capture the three anomaly types—spikes, level shifts, frequency changes—better than per-position ordinal encoding. A tiny MLP (32→16 ReLU→2) on these features will exceed label-linear accuracy at far lower inference cost (~600 MACs vs 64×256 table lookups). Failure would be dev accuracy ≤ label-linear or instructions/item > 10k.
```
```python
"""anofeat: 32 handcrafted temporal features + tiny MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features: 8 windows of 8 samples each → mean, std, min, max (32 dims).
MLP: 32 → 16 ReLU → 2. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x414E4F46, d=32, H=16, C=2; float32 feat_mu[32], feat_sd[32], W1[32][16], b1[16], W2[16][2], b2[2]."""
import json, math, struct, sys

import numpy as np

H, C = 16, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
WIN, STRIDE = 8, 8  # 8 windows of 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((n, 32), np.float32)
    for w in range(8):
        seg = Xf[:, w*8:(w+1)*8]
        feats[:, w*4 + 0] = seg.mean(axis=1)
        feats[:, w*4 + 1] = seg.std(axis=1)
        feats[:, w*4 + 2] = seg.min(axis=1)
        feats[:, w*4 + 3] = seg.max(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_raw.shape
    assert d == 64

    Z = extract_features(X_raw)  # (n, 32)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd  # z-score

    rng = np.random.default_rng(SEED)
    # init
    W1 = (rng.uniform(-1, 1, (32, H)) * math.sqrt(6.0 / 32)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_ep = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_ep):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = softmax_grad(h @ W2 + b2, yy)
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # pack weights
    # magic, d, H, C
    out = struct.pack("<4i", 0x414E4F46, 32, H, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* anofeat infer: 32 handcrafted features + 32→16→2 MLP.
 * ./infer weights.bin in.rec N  → writes N one-byte class records. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *hd = (float *)slurp(argv[1], &nw);
    if (nw < 4*sizeof(int32_t)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdi = (int32_t *)hd;
    if (hdi[0] != 0x414E4F46) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdi[1], H = hdi[2], C = hdi[3];
    if (d != 32 || H != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 4*sizeof(int32_t) + (32+32+32*16+16+16*2+2)*sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hdi + 4);
    const float *feat_mu = p; p += 32;
    const float *feat_sd = p; p += 32;
    const float *W1 = p; p += 32*16;
    const float *b1 = p; p += 16;
    const float *W2 = p; p += 16*2;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[32], hidden[16], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* 8 windows of 8: mean, std, min, max */
        for (int w = 0; w < 8; w++) {
            float sum = 0, sum2 = 0, mn = 255, mx = 0;
            for (int j = 0; j < 8; j++) {
                float v = xi[w*8 + j];
                sum += v; sum2 += v*v;
                if (v < mn) mn = v; if (v > mx) mx = v;
            }
            float mean = sum / 8.0f;
            float var = sum2 / 8.0f - mean*mean;
            float std = var > 0 ? sqrtf(var) : 0.0f;
            feat[w*4 + 0] = (mean - feat_mu[w*4 + 0]) / feat_sd[w*4 + 0];
            feat[w*4 + 1] = (std  - feat_mu[w*4 + 1]) / feat_sd[w*4 + 1];
            feat[w*4 + 2] = (mn   - feat_mu[w*4 + 2]) / feat_sd[w*4 + 2];
            feat[w*4 + 3] = (mx   - feat_mu[w*4 + 3]) / feat_sd[w*4 + 3];
        }

        /* hidden layer: 32 -> 16 ReLU */
        for (int u = 0; u < 16; u++) {
            float acc = b1[u];
            for (int j = 0; j < 32; j++) acc += feat[j] * W1[j*16 + u];
            hidden[u] = acc > 0 ? acc : 0;
        }
        /* output layer: 16 -> 2 */
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int u = 0; u < 16; u++) acc += hidden[u] * W2[u*2 + c];
            scores[c] = acc;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```