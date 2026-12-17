```hypothesis
Family: label-temporal. Anomalies (spike, level shift, frequency change) break the smooth sinusoidal structure; hand-crafted temporal features (differences, zero-crossings, local statistics) capture this better than per-byte linear models. A tiny MLP (H=16) on 16 deterministic features should beat label-linear accuracy at similar CPU cost (O(64) feature extraction + 16*16 MLP). Failure: if dev accuracy ≤ label-linear or instructions/item > 2× label-linear.
```
```python
"""label-temporal: temporal features + tiny MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Features (16): mean, std, min, max, range, mean|diff1|, max|diff1|, mean|diff2|, max|diff2|,
zero_crossings, mean_abs, max_abs, diff1_std, diff2_std, q25, q75 (quantiles).
MLP: 16->16 ReLU -> 2 softmax. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x54454D50, d=64, H=16, C=2, feat_mean[16], feat_std[16], W1[16][16], b1[16], W2[16][2], b2[2] (all float32 LE)."""
import json, math, struct, sys
import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8 -> (n, 16) float32 features"""
    n = X.shape[0]
    f = np.zeros((n, 16), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: min
    f[:, 2] = x.min(axis=1)
    # 3: max
    f[:, 3] = x.max(axis=1)
    # 4: range
    f[:, 4] = f[:, 3] - f[:, 2]
    # first differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    ad1 = np.abs(d1)
    # 5: mean|diff1|
    f[:, 5] = ad1.mean(axis=1)
    # 6: max|diff1|
    f[:, 6] = ad1.max(axis=1)
    # 12: diff1_std
    f[:, 12] = d1.std(axis=1)
    # second differences
    d2 = d1[:, 1:] - d1[:, :-1]  # (n, 62)
    ad2 = np.abs(d2)
    # 7: mean|diff2|
    f[:, 7] = ad2.mean(axis=1)
    # 8: max|diff2|
    f[:, 8] = ad2.max(axis=1)
    # 13: diff2_std
    f[:, 13] = d2.std(axis=1)
    # 9: zero crossings (sign changes in d1)
    signs = np.sign(d1)
    zc = (signs[:, 1:] * signs[:, :-1] < 0).sum(axis=1)
    f[:, 9] = zc.astype(np.float32)
    # 10: mean_abs
    f[:, 10] = np.abs(x).mean(axis=1)
    # 11: max_abs
    f[:, 11] = np.abs(x).max(axis=1)
    # 14: q25, 15: q75
    f[:, 14] = np.percentile(x, 25, axis=1)
    f[:, 15] = np.percentile(x, 75, axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)

    # Extract features
    F = extract_features(X)  # (n, 16)
    n, k = F.shape
    assert k == 16

    # Standardize features on training set
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    # Init MLP: 16 -> H ReLU -> C
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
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
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, H, C, feat_mean[16], feat_std[16], W1[16*16], b1[16], W2[16*2], b2[2]
    magic = 0x54454D50  # 'TEMP'
    out = struct.pack("<4i", magic, X.shape[1], H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-temporal: temporal features + tiny MLP. ./infer weights.bin in.rec N */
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

static void extract_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    // 0: mean
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += xf[i];
    feat[0] = sum / 64.0f;

    // 1: std, 2: min, 3: max, 10: mean_abs, 11: max_abs
    float mean = feat[0];
    float var = 0.0f, minv = xf[0], maxv = xf[0], mean_abs = 0.0f, max_abs = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        var += d * d;
        if (xf[i] < minv) minv = xf[i];
        if (xf[i] > maxv) maxv = xf[i];
        float ax = fabsf(xf[i]);
        mean_abs += ax;
        if (ax > max_abs) max_abs = ax;
    }
    feat[1] = sqrtf(var / 64.0f);
    feat[2] = minv;
    feat[3] = maxv;
    feat[4] = maxv - minv;  // range
    feat[10] = mean_abs / 64.0f;
    feat[11] = max_abs;

    // differences
    float d1[63], ad1[63];
    float sum_ad1 = 0.0f, max_ad1 = 0.0f, sum_d1 = 0.0f, sum_d1_sq = 0.0f;
    for (int i = 0; i < 63; i++) {
        d1[i] = xf[i+1] - xf[i];
        ad1[i] = fabsf(d1[i]);
        sum_ad1 += ad1[i];
        if (ad1[i] > max_ad1) max_ad1 = ad1[i];
        sum_d1 += d1[i];
        sum_d1_sq += d1[i] * d1[i];
    }
    feat[5] = sum_ad1 / 63.0f;  // mean|diff1|
    feat[6] = max_ad1;           // max|diff1|
    float mean_d1 = sum_d1 / 63.0f;
    feat[12] = sqrtf(sum_d1_sq / 63.0f - mean_d1 * mean_d1);  // diff1_std

    // second differences
    float d2[62], ad2[62];
    float sum_ad2 = 0.0f, max_ad2 = 0.0f, sum_d2 = 0.0f, sum_d2_sq = 0.0f;
    for (int i = 0; i < 62; i++) {
        d2[i] = d1[i+1] - d1[i];
        ad2[i] = fabsf(d2[i]);
        sum_ad2 += ad2[i];
        if (ad2[i] > max_ad2) max_ad2 = ad2[i];
        sum_d2 += d2[i];
        sum_d2_sq += d2[i] * d2[i];
    }
    feat[7] = sum_ad2 / 62.0f;  // mean|diff2|
    feat[8] = max_ad2;           // max|diff2|
    float mean_d2 = sum_d2 / 62.0f;
    feat[13] = sqrtf(sum_d2_sq / 62.0f - mean_d2 * mean_d2);  // diff2_std

    // 9: zero crossings in d1
    int zc = 0;
    for (int i = 0; i < 62; i++) {
        if (d1[i] * d1[i+1] < 0.0f) zc++;
    }
    feat[9] = (float)zc;

    // 14: q25, 15: q75 (approximate via sorting 64 values)
    float sorted[64];
    memcpy(sorted, xf, 64 * sizeof(float));
    for (int i = 1; i < 64; i++) {
        float key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) {
            sorted[j+1] = sorted[j];
            j--;
        }
        sorted[j+1] = key;
    }
    feat[14] = sorted[15];  // 25th percentile (0.25*63 ≈ 15)
    feat[15] = sorted[47];  // 75th percentile (0.75*63 ≈ 47)
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // expected size: 16 + 4*(16+16 + 16*16 + 16 + 16*2 + 2) = 16 + 4*322 = 1304
    if (nw != 16 + 4 * (16 + 16 + 16*16 + 16 + 16*2 + 2)) {
        fprintf(stderr, "bad weights size %ld != %d\n", nw, 16 + 4*322); return 3;
    }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + 16;
    const float *W1 = feat_std + 16;
    const float *b1 = W1 + 16*16;
    const float *W2 = b1 + 16;
    const float *b2 = W2 + 16*2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], z[16], h[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        extract_features(xi, feat);
        // standardize
        for (int j = 0; j < 16; j++) z[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        // MLP: 16 -> 16 ReLU -> 2
        for (int u = 0; u < 16; u++) {
            float acc = b1[u];
            for (int j = 0; j < 16; j++) acc += z[j] * W1[j*16 + u];
            h[u] = acc > 0.0f ? acc : 0.0f;
        }
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int u = 0; u < 16; u++) acc += h[u] * W2[u*2 + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```