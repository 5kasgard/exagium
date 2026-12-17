```hypothesis
The anomaly task injects spikes, level shifts, and frequency changes into noisy sinusoids.
Per-byte linear models ignore temporal structure; handcrafted features (differences, autocorrelations)
compress each 64-byte window into ~14 discriminative statistics. A tiny MLP on these features
should beat label-linear accuracy with far fewer inference operations.
Failure: if dev accuracy ≤ label-linear or instructions/item ≥ label-linear.
```
```python
"""label-temporal: temporal features + small MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features: mean, std, min, max, mean|diff1|, std(diff1), max|diff1|,
          mean|diff2|, std(diff2), max|diff2|, zero_crossings(diff1),
          autocorr lag1, lag2, lag3, energy.
MLP: 14 -> 32 ReLU -> 2 softmax. Adam lr=3e-3, L2=1e-4, batch=64, epochs=100.
Weights: magic(0x54454D31), nfeat, H, C; float32 feat_mean[nfeat], feat_std[nfeat],
         W1[nfeat*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H = 32  # hidden units
MAGIC = 0x54454D31  # 'TEM1'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 14) float64 features"""
    n = X_bytes.shape[0]
    # convert to float approx -1..1
    X = (X_bytes.astype(np.float64) - 127.5) / 127.5
    feats = np.zeros((n, 14), dtype=np.float64)
    # 0: mean, 1: std, 2: min, 3: max
    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)
    feats[:, 2] = X.min(axis=1)
    feats[:, 3] = X.max(axis=1)
    # first differences (63)
    diff1 = X[:, 1:] - X[:, :-1]
    ad1 = np.abs(diff1)
    feats[:, 4] = ad1.mean(axis=1)          # mean|diff1|
    feats[:, 5] = diff1.std(axis=1)         # std(diff1)
    feats[:, 6] = ad1.max(axis=1)           # max|diff1|
    # zero crossings of diff1
    sign = np.sign(diff1)
    zc = ((sign[:, 1:] * sign[:, :-1]) < 0).sum(axis=1)
    feats[:, 10] = zc.astype(np.float64)
    # second differences (62)
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    ad2 = np.abs(diff2)
    feats[:, 7] = ad2.mean(axis=1)          # mean|diff2|
    feats[:, 8] = diff2.std(axis=1)         # std(diff2)
    feats[:, 9] = ad2.max(axis=1)           # max|diff2|
    # autocorrelations
    energy = (X * X).sum(axis=1)
    feats[:, 13] = energy
    for lag, col in [(1, 11), (2, 12), (3, 13)]:
        if lag == 3:
            # reuse energy column? no, separate
            pass
    # lag1
    ac1 = (X[:, :-1] * X[:, 1:]).sum(axis=1) / energy
    feats[:, 11] = ac1
    # lag2
    ac2 = (X[:, :-2] * X[:, 2:]).sum(axis=1) / energy
    feats[:, 12] = ac2
    # lag3
    ac3 = (X[:, :-3] * X[:, 3:]).sum(axis=1) / energy
    feats[:, 13] = ac3  # overwrite energy with lag3? Let's keep energy separate.
    # Actually we have 14 features: indices 0-13. Let's reassign:
    # 0 mean, 1 std, 2 min, 3 max, 4 mean|d1|, 5 std(d1), 6 max|d1|,
    # 7 mean|d2|, 8 std(d2), 9 max|d2|, 10 zc(d1), 11 ac1, 12 ac2, 13 ac3.
    # Energy not included. That's fine.
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # compute features
    F = compute_features(X_bytes)  # (n, 14) float64
    nfeat = F.shape[1]

    # normalize features per training set
    feat_mean = F.mean(axis=0)
    feat_std = F.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)  # (n, nfeat)

    rng = np.random.default_rng(SEED)
    # MLP: nfeat -> H -> C
    W1 = (rng.uniform(-1, 1, (nfeat, H)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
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
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            gh = g @ W2.T * (a > 0)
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
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, nfeat, H, C
    out = struct.pack("<4i", MAGIC, nfeat, H, C)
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
/* label-temporal inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1).
 * Weights format: magic(0x54454D31), nfeat, H, C;
 *   feat_mean[nfeat], feat_std[nfeat] (float32);
 *   W1[nfeat*H], b1[H], W2[H*C], b2[C] (float32). */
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

/* compute 14 features from 64-byte window (uint8 0..255) into float dst[14] */
static void compute_features(const unsigned char *win, float *dst) {
    // convert to float -1..1
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (win[i] - 127.5f) / 127.5f;

    // 0 mean, 1 std, 2 min, 3 max
    float sum = 0, sum2 = 0, mn = x[0], mx = x[0];
    for (int i = 0; i < 64; i++) {
        float v = x[i];
        sum += v; sum2 += v * v;
        if (v < mn) mn = v; if (v > mx) mx = v;
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    float std = var > 0 ? sqrtf(var) : 0.0f;
    dst[0] = mean; dst[1] = std; dst[2] = mn; dst[3] = mx;

    // first differences (63)
    float diff1[63];
    for (int i = 0; i < 63; i++) diff1[i] = x[i+1] - x[i];
    // 4 mean|diff1|, 5 std(diff1), 6 max|diff1|, 10 zero crossings
    float sum_ad1 = 0, sum_d1 = 0, sum2_d1 = 0, max_ad1 = 0;
    for (int i = 0; i < 63; i++) {
        float d = diff1[i];
        float ad = fabsf(d);
        sum_ad1 += ad;
        sum_d1 += d;
        sum2_d1 += d * d;
        if (ad > max_ad1) max_ad1 = ad;
    }
    dst[4] = sum_ad1 / 63.0f;
    float mean_d1 = sum_d1 / 63.0f;
    float var_d1 = sum2_d1 / 63.0f - mean_d1 * mean_d1;
    dst[5] = var_d1 > 0 ? sqrtf(var_d1) : 0.0f;
    dst[6] = max_ad1;

    int zc = 0;
    for (int i = 1; i < 63; i++) {
        if (diff1[i] * diff1[i-1] < 0) zc++;
    }
    dst[10] = (float)zc;

    // second differences (62)
    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff1[i+1] - diff1[i];
    // 7 mean|diff2|, 8 std(diff2), 9 max|diff2|
    float sum_ad2 = 0, sum_d2 = 0, sum2_d2 = 0, max_ad2 = 0;
    for (int i = 0; i < 62; i++) {
        float d = diff2[i];
        float ad = fabsf(d);
        sum_ad2 += ad;
        sum_d2 += d;
        sum2_d2 += d * d;
        if (ad > max_ad2) max_ad2 = ad;
    }
    dst[7] = sum_ad2 / 62.0f;
    float mean_d2 = sum_d2 / 62.0f;
    float var_d2 = sum2_d2 / 62.0f - mean_d2 * mean_d2;
    dst[8] = var_d2 > 0 ? sqrtf(var_d2) : 0.0f;
    dst[9] = max_ad2;

    // autocorrelations lag 1,2,3
    float energy = sum2; // sum of squares
    if (energy == 0) energy = 1.0f;
    float ac1 = 0, ac2 = 0, ac3 = 0;
    for (int i = 0; i < 63; i++) ac1 += x[i] * x[i+1];
    for (int i = 0; i < 62; i++) ac2 += x[i] * x[i+2];
    for (int i = 0; i < 61; i++) ac3 += x[i] * x[i+3];
    dst[11] = ac1 / energy;
    dst[12] = ac2 / energy;
    dst[13] = ac3 / energy;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x54454D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || nfeat != 14 || H != 32) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // pointer arithmetic
    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += nfeat;
    const float *feat_std  = p; p += nfeat;
    const float *W1 = p; p += (long)nfeat * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    // expected size check
    long expected = 16 + 4L * (nfeat * 2 + (long)nfeat * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // normalize
        for (int j = 0; j < nfeat; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        // hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < nfeat; j++) sum += feat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```