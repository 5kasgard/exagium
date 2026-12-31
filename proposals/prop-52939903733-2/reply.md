```hypothesis
Family: label-tsfeat (time-series feature linear). The anomaly task contains three anomaly types (spike, level shift, frequency change) that are more easily detected in the difference domain. We engineer three feature groups from the 64 raw bytes: the bytes themselves (z-scored per position), first differences (63), and second differences (62). A single logistic regression layer on these 189 normalized features should capture spike/diff energy and curvature changes better than raw bytes alone, while remaining a linear model with identical inference cost structure to label-linear. If dev accuracy does not exceed label-linear by at least 0.005, the feature engineering does not help.
```

```python
"""label-tsfeat: linear model on raw + first-diff + second-diff features for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features: 64 raw (z-scored per position), 63 first differences (z-scored per lag), 62 second differences (z-scored per lag).
Logistic regression with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Weights format: magic=0x54534631 (TSF1), nf, H=0, C, mean[nf], std[nf], W[nf*C], b[C] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534631  # "TSF1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    Xf = X.astype(np.float32)
    # raw
    raw = Xf
    # first differences: 63
    diff1 = Xf[:, 1:] - Xf[:, :-1]
    # second differences: 62
    diff2 = Xf[:, 2:] - 2 * Xf[:, 1:-1] + Xf[:, :-2]
    # concatenate: 64 + 63 + 62 = 189
    return np.concatenate([raw, diff1, diff2], axis=1)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Build features
    F = build_features(X)  # (n, 189)
    n, nf = F.shape

    # Per-feature z-score on training set
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Zn = (F - mu) / sd  # (n, nf)

    # Logistic regression (no hidden layer)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (nf, C)) * math.sqrt(6.0 / nf)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zn[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, nf, H=0, C, mean[nf], std[nf], W[nf*C], b[C]
    out = struct.pack("<4i", MAGIC, nf, 0, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tsfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   int32 magic (0x54534631), int32 nf (189), int32 H (0), int32 C (2)
 *   float32 mean[nf], float32 std[nf], float32 W[nf*C], float32 b[C] */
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
    if (nw < 16 || hd[0] != 0x54534631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nf = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C != 2 || nf != 189) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + (size_t)nf * 2 * 4 + (size_t)nf * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + nf;
    const float *W    = std + nf;
    const float *b    = W + (size_t)nf * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(nf * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // raw bytes (0..63)
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            feat[j] = (v - mean[j]) / std[j];
        }
        // first differences (64..126)
        for (int j = 0; j < 63; j++) {
            float v = (float)xi[j+1] - (float)xi[j];
            feat[64 + j] = (v - mean[64 + j]) / std[64 + j];
        }
        // second differences (127..188)
        for (int j = 0; j < 62; j++) {
            float v = (float)xi[j+2] - 2.0f * (float)xi[j+1] + (float)xi[j];
            feat[127 + j] = (v - mean[127 + j]) / std[127 + j];
        }

        // linear scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < nf; f++) {
            float xf = feat[f];
            for (int c = 0; c < C; c++) scores[c] += xf * W[(size_t)f * C + c];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```