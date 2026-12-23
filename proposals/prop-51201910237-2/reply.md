```hypothesis
Family: label-feat (fixed handcrafted features + linear classifier)
Why: Anomalies (spike, level shift, frequency change) manifest strongly in derivative and spectral features, which are low-dimensional and noise-robust. A linear model on 14 time-domain features (mean, std, diff stats, zero-crossings, energies, autocorrelation) should capture these with far fewer parameters and lower CPU cost than per-byte embeddings.
Failure: If dev accuracy is not higher than label-linear (or similar accuracy but higher CPU cost), the feature set is insufficient or the linear boundary is too simple.
```

```python
"""label-feat: handcrafted time-domain features + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # 'FEAT'
VERSION = 1
N_FEATURES = 14


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(bytes64):
    """bytes64: uint8 array length 64 -> float32 features[14]"""
    # inverse quantization: (x+4)/8*255 -> x = byte/255*8 - 4
    arr = (bytes64.astype(np.float32) / 255.0) * 8.0 - 4.0
    diff1 = np.diff(arr)                 # 63
    diff2 = np.diff(diff1)               # 62

    feats = np.empty(N_FEATURES, dtype=np.float32)
    feats[0] = arr.mean()
    feats[1] = arr.std()
    feats[2] = diff1.max()
    feats[3] = diff1.min()
    feats[4] = np.abs(diff1).max()
    feats[5] = diff2.max()
    feats[6] = diff2.min()
    feats[7] = np.abs(diff2).max()
    feats[8] = np.sum((diff1[:-1] * diff1[1:]) < 0)  # zero crossings
    feats[9] = np.sum(diff1 * diff1)
    feats[10] = np.sum(diff2 * diff2)
    # autocorrelation at lag 1
    if feats[1] > 1e-8:
        feats[11] = np.corrcoef(arr[:-1], arr[1:])[0, 1]
    else:
        feats[11] = 0.0
    # extra: mean absolute diff1, mean absolute diff2
    feats[12] = np.abs(diff1).mean()
    feats[13] = np.abs(diff2).mean()
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    C = card["classes"]
    assert C == 2

    n = len(train_in)
    X = np.empty((n, N_FEATURES), dtype=np.float32)
    for i, rec in enumerate(train_in):
        assert len(rec) == 64
        X[i] = compute_features(np.frombuffer(rec, dtype=np.uint8))
    y = np.array([r[0] for r in train_key], dtype=np.int64)

    # standardize features on training set
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-8] = 1.0
    X = (X - mean) / std

    rng = np.random.default_rng(SEED)
    # linear model: W [N_FEATURES, C], b [C]
    W = (rng.uniform(-1, 1, (N_FEATURES, C)) * math.sqrt(6.0 / N_FEATURES)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits = xb @ W + b
            g = softmax_grad(logits, yb)
            grad_W = xb.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, version, n_features, n_classes, mean, std, W, b
    header = struct.pack("<4i", MAGIC, VERSION, N_FEATURES, C)
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-feat infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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

static void compute_features(const unsigned char *bytes, float *feats,
                             const float *mean, const float *std) {
    float arr[64];
    for (int i = 0; i < 64; i++) arr[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;

    float diff1[63], diff2[62];
    for (int i = 0; i < 63; i++) diff1[i] = arr[i+1] - arr[i];
    for (int i = 0; i < 62; i++) diff2[i] = diff1[i+1] - diff1[i];

    // raw features
    float raw[14];
    raw[0] = 0; for (int i=0;i<64;i++) raw[0] += arr[i]; raw[0] /= 64.0f;          // mean
    raw[1] = 0; for (int i=0;i<64;i++) raw[1] += (arr[i]-raw[0])*(arr[i]-raw[0]); raw[1] = sqrtf(raw[1]/64.0f); // std

    raw[2] = diff1[0]; raw[3] = diff1[0]; raw[4] = fabsf(diff1[0]);
    for (int i=1;i<63;i++) {
        if (diff1[i] > raw[2]) raw[2] = diff1[i];
        if (diff1[i] < raw[3]) raw[3] = diff1[i];
        float ad = fabsf(diff1[i]); if (ad > raw[4]) raw[4] = ad;
    }
    raw[5] = diff2[0]; raw[6] = diff2[0]; raw[7] = fabsf(diff2[0]);
    for (int i=1;i<62;i++) {
        if (diff2[i] > raw[5]) raw[5] = diff2[i];
        if (diff2[i] < raw[6]) raw[6] = diff2[i];
        float ad = fabsf(diff2[i]); if (ad > raw[7]) raw[7] = ad;
    }
    raw[8] = 0; for (int i=0;i<62;i++) if (diff1[i]*diff1[i+1] < 0) raw[8] += 1.0f; // zero crossings
    raw[9] = 0; for (int i=0;i<63;i++) raw[9] += diff1[i]*diff1[i];
    raw[10] = 0; for (int i=0;i<62;i++) raw[10] += diff2[i]*diff2[i];
    // autocorr lag 1
    if (raw[1] > 1e-8f) {
        float cov = 0; for (int i=0;i<63;i++) cov += (arr[i]-raw[0])*(arr[i+1]-raw[0]);
        raw[11] = cov / (63.0f * raw[1] * raw[1]);
    } else raw[11] = 0.0f;
    raw[12] = 0; for (int i=0;i<63;i++) raw[12] += fabsf(diff1[i]); raw[12] /= 63.0f;
    raw[13] = 0; for (int i=0;i<62;i++) raw[13] += fabsf(diff2[i]); raw[13] /= 62.0f;

    // standardize
    for (int j=0;j<14;j++) feats[j] = (raw[j] - mean[j]) / std[j];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454154 || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[2], C = hd[3];
    if (C != 2 || n_feat != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2 * n_feat + n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + n_feat;
    const float *W    = std + n_feat;
    const float *b    = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[14], scores[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats, mean, std);
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < n_feat; j++) {
            float fj = feats[j];
            for (int c = 0; c < C; c++) scores[c] += fj * W[(long)j * C + c];
        }
        out_byte = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```