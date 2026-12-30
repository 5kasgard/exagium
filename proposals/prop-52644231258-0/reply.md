```hypothesis
The anomalies (spike, level shift, frequency change) produce clear deviations in simple time-domain statistics of a 64-sample window. A linear classifier on a small set of handcrafted features (mean, std, range, first/second difference moments, lag-1 autocorrelation) should capture these deviations with near-zero inference cost. If this family cannot exceed ~0.97 accuracy on dev, the anomalies require more complex temporal modeling than these statistics provide.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544C31  # "STL1"
D_FEAT = 7

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 7) float32"""
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float32)
    feats = np.zeros((n, D_FEAT), dtype=np.float32)
    # 0: mean
    feats[:, 0] = X.mean(axis=1)
    # 1: std
    feats[:, 1] = X.std(axis=1)
    # 2: range
    feats[:, 2] = X.max(axis=1) - X.min(axis=1)
    # first differences
    diff1 = X[:, 1:] - X[:, :-1]  # (n, 63)
    abs_diff1 = np.abs(diff1)
    # 3: mean abs first diff
    feats[:, 3] = abs_diff1.mean(axis=1)
    # 4: max abs first diff
    feats[:, 4] = abs_diff1.max(axis=1)
    # second differences
    diff2 = diff1[:, 1:] - diff1[:, :-1]  # (n, 62)
    abs_diff2 = np.abs(diff2)
    # 5: mean abs second diff
    feats[:, 5] = abs_diff2.mean(axis=1)
    # 6: lag-1 autocorrelation (Pearson on consecutive pairs)
    x1 = X[:, :-1]
    x2 = X[:, 1:]
    num = (x1 * x2).sum(axis=1)
    den = np.sqrt((x1 * x1).sum(axis=1) * (x2 * x2).sum(axis=1)) + 1e-8
    feats[:, 6] = num / den
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Z = extract_features(X_bytes)
    n, d = Z.shape
    assert d == D_FEAT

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
            # softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights: magic, d, H=0, C; then W (d*C floats row-major), then b (C floats)
    out = struct.pack("<4i", MAGIC, d, 0, C)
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
    if (nw < 16 || hd[0] != 0x53544C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 7 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)d * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)d * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute 7 features
        float sum = 0.0f, sum2 = 0.0f;
        unsigned char mn = 255, mx = 0;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
            if (xi[j] < mn) mn = xi[j];
            if (xi[j] > mx) mx = xi[j];
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean * mean);
        float range = (float)(mx - mn);

        float abs_diff1_sum = 0.0f, abs_diff1_max = 0.0f;
        float abs_diff2_sum = 0.0f;
        float ac_num = 0.0f, ac_den1 = 0.0f, ac_den2 = 0.0f;
        float prev = xi[0], prev_diff = 0.0f;
        for (int j = 1; j < 64; j++) {
            float cur = xi[j];
            float diff = cur - prev;
            float ad = fabsf(diff);
            abs_diff1_sum += ad;
            if (ad > abs_diff1_max) abs_diff1_max = ad;
            if (j >= 2) {
                float diff2 = diff - prev_diff;
                abs_diff2_sum += fabsf(diff2);
            }
            ac_num += prev * cur;
            ac_den1 += prev * prev;
            ac_den2 += cur * cur;
            prev_diff = diff;
            prev = cur;
        }
        float mean_abs_diff1 = abs_diff1_sum / 63.0f;
        float mean_abs_diff2 = abs_diff2_sum / 62.0f;
        float ac = ac_num / (sqrtf(ac_den1 * ac_den2) + 1e-8f);

        float feats[7] = {mean, std, range, mean_abs_diff1, abs_diff1_max, mean_abs_diff2, ac};

        // linear scores
        float scores[2] = {b[0], b[1]};
        for (int c = 0; c < 2; c++) {
            for (int j = 0; j < 7; j++) {
                scores[c] += feats[j] * W[j * 2 + c];
            }
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```