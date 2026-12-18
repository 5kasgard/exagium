```hypothesis
Family: label-feat-linear (linear classifier on handcrafted features).
Why: Anomalies (spike, level shift, frequency change) are local non-linear patterns in the 64-sample quantized sinusoid. A linear model on raw bytes cannot capture them well. A small set of statistics (mean, variance, first/second differences, half-window splits) makes these patterns linearly separable. The feature extractor is O(64) with a tiny constant; the linear head has only 12*2 weights. This should beat label-linear's 16k weights on accuracy and be far cheaper.
Failure: If dev accuracy does not exceed label-linear, the features are insufficient.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
D = 12  # number of features
MAGIC = 0x46454154  # "FEAT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (N, 64) uint8 -> (N, D) float32
    N = X.shape[0]
    f = np.zeros((N, D), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: variance
    f[:, 1] = x.var(axis=1)
    # first differences (63)
    d1 = x[:, 1:] - x[:, :-1]
    # 2: mean of d1
    f[:, 2] = d1.mean(axis=1)
    # 3: variance of d1
    f[:, 3] = d1.var(axis=1)
    # 4: max absolute d1
    f[:, 4] = np.abs(d1).max(axis=1)
    # second differences (62)
    d2 = d1[:, 1:] - d1[:, :-1]
    # 5: mean of d2
    f[:, 5] = d2.mean(axis=1)
    # 6: variance of d2
    f[:, 6] = d2.var(axis=1)
    # 7: max absolute d2
    f[:, 7] = np.abs(d2).max(axis=1)
    # half-window stats
    first = x[:, :32]
    second = x[:, 32:]
    # 8: mean first half
    f[:, 8] = first.mean(axis=1)
    # 9: mean second half
    f[:, 9] = second.mean(axis=1)
    # 10: variance first half
    f[:, 10] = first.var(axis=1)
    # 11: variance second half
    f[:, 11] = second.var(axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    # compute features
    F = compute_features(X)
    # normalize features (per feature) on training set
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Fn = (F - mu) / sd
    n, k = Fn.shape
    assert k == D
    rng = np.random.default_rng(SEED)
    # linear logistic regression
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Fn[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights: magic, D, C, mu[D], sd[D], W[D*C], b[C]
    out = struct.pack("<3i", MAGIC, D, C)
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
    if (nw < 12 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], C = hd[2];
    if (D != 12 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + (long)(2*D + D*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + D;
    const float *W = sd + D;
    const float *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert to float once
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        // feature 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        feat[0] = sum / 64.0f;
        // feature 1: variance
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - feat[0]; var += d * d; }
        feat[1] = var / 64.0f;
        // first differences
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        // feature 2: mean d1
        sum = 0.0f; for (int j = 0; j < 63; j++) sum += d1[j];
        feat[2] = sum / 63.0f;
        // feature 3: variance d1
        var = 0.0f; for (int j = 0; j < 63; j++) { float d = d1[j] - feat[2]; var += d * d; }
        feat[3] = var / 63.0f;
        // feature 4: max |d1|
        float maxabs = 0.0f;
        for (int j = 0; j < 63; j++) { float a = fabsf(d1[j]); if (a > maxabs) maxabs = a; }
        feat[4] = maxabs;
        // second differences
        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];
        // feature 5: mean d2
        sum = 0.0f; for (int j = 0; j < 62; j++) sum += d2[j];
        feat[5] = sum / 62.0f;
        // feature 6: variance d2
        var = 0.0f; for (int j = 0; j < 62; j++) { float d = d2[j] - feat[5]; var += d * d; }
        feat[6] = var / 62.0f;
        // feature 7: max |d2|
        maxabs = 0.0f;
        for (int j = 0; j < 62; j++) { float a = fabsf(d2[j]); if (a > maxabs) maxabs = a; }
        feat[7] = maxabs;
        // half windows
        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += xf[j];
        for (int j = 32; j < 64; j++) sum_second += xf[j];
        feat[8] = sum_first / 32.0f;
        feat[9] = sum_second / 32.0f;
        // variance first half
        var = 0.0f; for (int j = 0; j < 32; j++) { float d = xf[j] - feat[8]; var += d * d; }
        feat[10] = var / 32.0f;
        // variance second half
        var = 0.0f; for (int j = 32; j < 64; j++) { float d = xf[j] - feat[9]; var += d * d; }
        feat[11] = var / 32.0f;
        // normalize and linear
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int d = 0; d < D; d++) {
            float z = (feat[d] - mu[d]) / sd[d];
            for (int c = 0; c < C; c++) score[c] += z * W[(long)d * C + c];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```