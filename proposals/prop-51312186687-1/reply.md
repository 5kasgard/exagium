```hypothesis
Family: label-statlinear (statistical features + logistic regression).
Why: Anomalies are spikes, level shifts, frequency changes. These produce distinct signatures in max absolute first/second differences, which a linear model on raw bytes cannot capture. Six handcrafted features (mean, std, max, min, max|Δ|, max|Δ²|) reduce dimensionality and make inference ~100 FLOPs/item.
Failure: If dev accuracy ≤ label-linear, or if anomalies are not characterized by these statistics (e.g., subtle phase shifts).
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X_bytes):
    n = X_bytes.shape[0]
    feats = np.zeros((n, 6), dtype=np.float32)
    X = X_bytes.astype(np.float32)
    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)
    feats[:, 2] = X.max(axis=1)
    feats[:, 3] = X.min(axis=1)
    diff1 = np.abs(X[:, 1:] - X[:, :-1])
    feats[:, 4] = diff1.max(axis=1)
    diff2 = np.abs(X[:, 2:] - 2*X[:, 1:-1] + X[:, :-2])
    feats[:, 5] = diff2.max(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    Z = compute_features(X_bytes)
    n, d = Z.shape
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x53544154, d, 0, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C != 2 || d != 6) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2L * d + (long)d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *W = sd + d;
    const float *b = W + (long)d * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[6];
    float scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xi[j];
        feat[0] = sum / 64.0f;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) {
            float diff = xi[j] - feat[0];
            var += diff * diff;
        }
        feat[1] = sqrtf(var / 64.0f);
        float maxv = xi[0], minv = xi[0];
        for (int j = 1; j < 64; j++) {
            if (xi[j] > maxv) maxv = xi[j];
            if (xi[j] < minv) minv = xi[j];
        }
        feat[2] = maxv;
        feat[3] = minv;
        float max_diff1 = 0.0f;
        for (int j = 1; j < 64; j++) {
            float diff = fabsf((float)xi[j] - (float)xi[j-1]);
            if (diff > max_diff1) max_diff1 = diff;
        }
        feat[4] = max_diff1;
        float max_diff2 = 0.0f;
        for (int j = 2; j < 64; j++) {
            float diff = fabsf((float)xi[j] - 2.0f*(float)xi[j-1] + (float)xi[j-2]);
            if (diff > max_diff2) max_diff2 = diff;
        }
        feat[5] = max_diff2;
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < d; f++) {
            float val = (feat[f] - mu[f]) / sd[f];
            for (int c = 0; c < C; c++) {
                scores[c] += val * W[(long)f * C + c];
            }
        }
        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```