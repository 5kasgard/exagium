```hypothesis
The anomaly windows contain three types of deviations from a noisy sinusoid: spikes (large single-sample deviations), level shifts (sudden mean change), and frequency changes (altered periodicity). These manifest strongly in a few low-order statistics: max absolute difference (spikes), mean and variance (level shifts), and autocorrelation at lags 1–2 (frequency changes). A linear model on 8 handcrafted statistics (mean, variance, min, max, max diff, zero crossings, ACF1, ACF2) should capture these anomalies with near-optimal accuracy while being extremely fast at inference (only 8 features, no per-byte tables). If dev accuracy does not exceed label-linear by at least 0.5%, the feature set is insufficient.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def featurize(X):  # X: (n, 64) uint8
    n = X.shape[0]
    # convert to float in [-4, 4] as per card encoding: (x+4)/8*255 -> x = byte/255*8 - 4
    f = (X.astype(np.float32) / 255.0) * 8.0 - 4.0
    feats = np.zeros((n, 8), dtype=np.float32)
    # 0: mean
    feats[:, 0] = f.mean(axis=1)
    # 1: variance
    feats[:, 1] = f.var(axis=1)
    # 2: min
    feats[:, 2] = f.min(axis=1)
    # 3: max
    feats[:, 3] = f.max(axis=1)
    # 4: max absolute difference between consecutive samples
    diff = np.abs(f[:, 1:] - f[:, :-1])
    feats[:, 4] = diff.max(axis=1)
    # 5: zero crossings of (f - mean)
    centered = f - feats[:, 0:1]
    signs = np.sign(centered)
    # ignore zeros
    signs[signs == 0] = 1
    crossings = (signs[:, 1:] * signs[:, :-1] < 0).sum(axis=1)
    feats[:, 5] = crossings
    # 6: autocorrelation at lag 1
    # normalized by variance (already computed)
    prod = (centered[:, :-1] * centered[:, 1:]).mean(axis=1)
    feats[:, 6] = np.where(feats[:, 1] > 1e-6, prod / feats[:, 1], 0.0)
    # 7: autocorrelation at lag 2
    if f.shape[1] > 2:
        prod2 = (centered[:, :-2] * centered[:, 2:]).mean(axis=1)
        feats[:, 7] = np.where(feats[:, 1] > 1e-6, prod2 / feats[:, 1], 0.0)
    else:
        feats[:, 7] = 0.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    F = 8  # number of features

    X = featurize(X_raw)
    # normalize features
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Xn = (X - mu) / sd

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Xn[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, F, C, mu[F], sd[F], W[F*C], b[C] (all float32 little-endian)
    out = struct.pack("<3i", MAGIC, F, C)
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C != 2 || F != 8) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + (long)F * 4 * 2 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + F;
    const float *W  = sd + F;
    const float *b  = W  + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert bytes to float in [-4,4]
        float sum = 0.0f, sum2 = 0.0f;
        float minv = 1e9f, maxv = -1e9f;
        float maxdiff = 0.0f;
        float prev = (xi[0] / 255.0f) * 8.0f - 4.0f;
        sum += prev; sum2 += prev * prev;
        if (prev < minv) minv = prev;
        if (prev > maxv) maxv = prev;

        for (int j = 1; j < 64; j++) {
            float cur = (xi[j] / 255.0f) * 8.0f - 4.0f;
            sum += cur; sum2 += cur * cur;
            if (cur < minv) minv = cur;
            if (cur > maxv) maxv = cur;
            float d = fabsf(cur - prev);
            if (d > maxdiff) maxdiff = d;
            prev = cur;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        if (var < 0) var = 0; // numerical

        // zero crossings
        int crossings = 0;
        float cprev = (xi[0] / 255.0f) * 8.0f - 4.0f - mean;
        if (cprev == 0) cprev = 1e-6f;
        for (int j = 1; j < 64; j++) {
            float ccur = (xi[j] / 255.0f) * 8.0f - 4.0f - mean;
            if (ccur == 0) ccur = 1e-6f;
            if (cprev * ccur < 0) crossings++;
            cprev = ccur;
        }

        // autocorrelation lag 1 and 2
        float acf1 = 0.0f, acf2 = 0.0f;
        if (var > 1e-6f) {
            float prod1 = 0.0f, prod2 = 0.0f;
            for (int j = 0; j < 63; j++) {
                float a = (xi[j] / 255.0f) * 8.0f - 4.0f - mean;
                float b = (xi[j+1] / 255.0f) * 8.0f - 4.0f - mean;
                prod1 += a * b;
            }
            acf1 = prod1 / 63.0f / var;
            if (64 > 2) {
                for (int j = 0; j < 62; j++) {
                    float a = (xi[j] / 255.0f) * 8.0f - 4.0f - mean;
                    float b = (xi[j+2] / 255.0f) * 8.0f - 4.0f - mean;
                    prod2 += a * b;
                }
                acf2 = prod2 / 62.0f / var;
            }
        }

        feat[0] = mean; feat[1] = var; feat[2] = minv; feat[3] = maxv;
        feat[4] = maxdiff; feat[5] = (float)crossings; feat[6] = acf1; feat[7] = acf2;

        // normalize
        for (int j = 0; j < F; j++) {
            feat[j] = (feat[j] - mu[j]) / sd[j];
        }

        // linear scores
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < F; j++) {
            scores[0] += feat[j] * W[j * C + 0];
            scores[1] += feat[j] * W[j * C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```