```hypothesis
Family: label-feat-linear – logistic regression on 8 handcrafted temporal features (mean, variance, range, max deviation, half-window mean diff, total variation, max first difference, zero-crossing rate). Anomalies (spike, level shift, frequency change) produce strong signals in these features, so a linear model on them should outperform a linear model on 64 independent bytes while using 8× fewer multiply-adds at inference. If dev accuracy does not beat label-linear, the raw byte linear model already captures these statistics or the features are insufficient.
```
```python
"""label-feat-linear: logistic regression on 8 handcrafted temporal features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x46454154, int32 d=8, H=0, C=2; float32 W[8][2], b[2]."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):  # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    feats = np.zeros((n, 8), dtype=np.float32)
    X = X_bytes.astype(np.float32)
    for i in range(n):
        x = X[i]
        mean = x.mean()
        feats[i, 0] = mean
        feats[i, 1] = x.var()
        feats[i, 2] = x.max() - x.min()
        feats[i, 3] = np.abs(x - mean).max()
        feats[i, 4] = x[:32].mean() - x[32:].mean()
        diff = np.abs(np.diff(x))
        feats[i, 5] = diff.sum()
        feats[i, 6] = diff.max()
        # zero-crossing rate of (x - mean)
        z = x - mean
        crossings = ((z[:-1] * z[1:]) < 0).sum()
        feats[i, 7] = crossings / 63.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Z = extract_features(X_bytes)
    n, d = Z.shape
    assert d == 8
    rng = np.random.default_rng(SEED)
    # Logistic regression weights: W[d, C], b[C]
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
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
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
    # Write weights
    magic = 0x46454154  # "FEAT"
    out = struct.pack("<4i", magic, d, 0, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-feat-linear inference: ./infer weights.bin in.rec N
 * Computes 8 temporal features per 64-byte window, applies logistic regression. */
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
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 8 || H != 0 || C != 2 || nw != 16 + 4L * (d * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 4);
    const float *b = W + d * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[8], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // Compute features
        float sum = 0.0f, sum2 = 0.0f;
        float minv = 255.0f, maxv = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        float range = maxv - minv;
        float max_dev = 0.0f;
        for (int j = 0; j < 64; j++) {
            float dev = fabsf((float)xi[j] - mean);
            if (dev > max_dev) max_dev = dev;
        }
        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += (float)xi[j];
        for (int j = 32; j < 64; j++) sum_second += (float)xi[j];
        float half_diff = sum_first / 32.0f - sum_second / 32.0f;
        float total_var = 0.0f, max_diff = 0.0f;
        float prev = (float)xi[0];
        for (int j = 1; j < 64; j++) {
            float cur = (float)xi[j];
            float diff = fabsf(cur - prev);
            total_var += diff;
            if (diff > max_diff) max_diff = diff;
            prev = cur;
        }
        float zero_cross = 0.0f;
        float z_prev = (float)xi[0] - mean;
        for (int j = 1; j < 64; j++) {
            float z_cur = (float)xi[j] - mean;
            if (z_prev * z_cur < 0.0f) zero_cross += 1.0f;
            z_prev = z_cur;
        }
        zero_cross /= 63.0f;

        feats[0] = mean;
        feats[1] = var;
        feats[2] = range;
        feats[3] = max_dev;
        feats[4] = half_diff;
        feats[5] = total_var;
        feats[6] = max_diff;
        feats[7] = zero_cross;

        // Linear scores
        for (int c = 0; c < 2; c++) {
            float s = b[c];
            for (int j = 0; j < 8; j++) s += feats[j] * W[j * 2 + c];
            scores[c] = s;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```