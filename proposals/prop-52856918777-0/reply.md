```hypothesis
Family: feat-linear (fixed handcrafted features + linear classifier).
Why: The anomaly types (spike, level shift, frequency change) are easily captured by simple statistics on the raw signal and its first/second differences. A linear model on 16 such features is extremely fast at inference (≈500 ops/item) and should exceed the 0.988 accuracy of the best conv models while being far cheaper.
Failure indicator: If dev accuracy stays below 0.985, the features are insufficient and we need a non-linear head.
```
```python
import json, math, struct, sys

import numpy as np

# 16 handcrafted features per 64-byte window
FEATURE_NAMES = [
    "mean", "std",
    "diff_mean", "diff_std", "diff_max_abs", "diff_min", "diff_max", "diff_spike_cnt",
    "diff2_mean", "diff2_std", "diff2_max_abs",
    "acf1", "acf2",
    "max_val", "min_val", "range_val"
]
F = len(FEATURE_NAMES)
C = 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # "FEAT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(bytes_64):
    """bytes_64: np.array uint8 shape (64,) -> float32 features (F,)"""
    x = bytes_64.astype(np.float32)
    feats = np.empty(F, dtype=np.float32)
    feats[0] = np.mean(x)
    feats[1] = np.std(x)
    diff = x[1:] - x[:-1]
    feats[2] = np.mean(diff)
    feats[3] = np.std(diff)
    feats[4] = np.max(np.abs(diff))
    feats[5] = np.min(diff)
    feats[6] = np.max(diff)
    feats[7] = np.sum(np.abs(diff) > 20.0)
    diff2 = diff[1:] - diff[:-1]
    feats[8] = np.mean(diff2)
    feats[9] = np.std(diff2)
    feats[10] = np.max(np.abs(diff2))
    # autocorrelation lag 1 and 2
    if feats[1] > 0:
        feats[11] = np.corrcoef(x[:-1], x[1:])[0,1]
        feats[12] = np.corrcoef(x[:-2], x[2:])[0,1]
    else:
        feats[11] = feats[12] = 0.0
    feats[13] = np.max(x)
    feats[14] = np.min(x)
    feats[15] = feats[13] - feats[14]
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # compute feature matrix
    X_feat = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        X_feat[i] = compute_features(X_bytes[i])

    # standardize features on training set
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X_feat = (X_feat - feat_mean) / feat_std

    # split: last 20% for validation (tuning split)
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    train_idx, val_idx = idx[:split], idx[split:]

    # linear model: W[F, C], b[C]
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    best_val_acc = -1.0
    best_epoch = 0
    best_W, best_b = W.copy(), b.copy()

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / max(1, len(train_idx))))
    for epoch in range(epochs):
        rng.shuffle(train_idx)
        for s in range(0, len(train_idx), BATCH):
            batch_idx = train_idx[s:s+BATCH]
            z, yy = X_feat[batch_idx], y[batch_idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t = epoch * (len(train_idx)//BATCH + 1) + s//BATCH + 1
            for p, gr, (m, v) in zip(params, [grad_W, grad_b], state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

        # validation accuracy
        val_logits = X_feat[val_idx] @ W + b
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y[val_idx]).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_W, best_b = W.copy(), b.copy()

    # retrain on all data for best_epoch+1 epochs (deterministic)
    W, b = best_W, best_b
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    for epoch in range(best_epoch + 1):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s+BATCH]
            z, yy = X_feat[batch_idx], y[batch_idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t = epoch * (n//BATCH + 1) + s//BATCH + 1
            for p, gr, (m, v) in zip(params, [grad_W, grad_b], state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # write weights.bin
    # header: magic, F, C
    # then F means, F stds, F*C W (row-major), C b
    out = struct.pack("<3i", MAGIC, F, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* feat-linear inference: ./infer weights.bin in.rec N */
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

/* compute 16 features from 64 bytes */
static void compute_features(const unsigned char *bytes, float *feats) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)bytes[i];

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 64; i++) { sum += x[i]; sum2 += x[i]*x[i]; }
    float mean = sum / 64.0f;
    float std = sqrtf(sum2 / 64.0f - mean*mean);
    feats[0] = mean; feats[1] = std;

    float diff[63];
    for (int i = 0; i < 63; i++) diff[i] = x[i+1] - x[i];
    float dsum = 0.0f, dsum2 = 0.0f;
    float dmax = diff[0], dmin = diff[0], dmax_abs = fabsf(diff[0]);
    int spike_cnt = 0;
    for (int i = 0; i < 63; i++) {
        dsum += diff[i];
        dsum2 += diff[i]*diff[i];
        if (diff[i] > dmax) dmax = diff[i];
        if (diff[i] < dmin) dmin = diff[i];
        float ad = fabsf(diff[i]);
        if (ad > dmax_abs) dmax_abs = ad;
        if (ad > 20.0f) spike_cnt++;
    }
    feats[2] = dsum / 63.0f;
    feats[3] = sqrtf(dsum2 / 63.0f - feats[2]*feats[2]);
    feats[4] = dmax_abs;
    feats[5] = dmin;
    feats[6] = dmax;
    feats[7] = (float)spike_cnt;

    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff[i+1] - diff[i];
    float d2sum = 0.0f, d2sum2 = 0.0f, d2max_abs = fabsf(diff2[0]);
    for (int i = 0; i < 62; i++) {
        d2sum += diff2[i];
        d2sum2 += diff2[i]*diff2[i];
        float ad = fabsf(diff2[i]);
        if (ad > d2max_abs) d2max_abs = ad;
    }
    feats[8] = d2sum / 62.0f;
    feats[9] = sqrtf(d2sum2 / 62.0f - feats[8]*feats[8]);
    feats[10] = d2max_abs;

    // autocorrelation lag 1 and 2
    if (std > 0.0f) {
        float cov1 = 0.0f, cov2 = 0.0f;
        for (int i = 0; i < 63; i++) cov1 += (x[i] - mean) * (x[i+1] - mean);
        for (int i = 0; i < 62; i++) cov2 += (x[i] - mean) * (x[i+2] - mean);
        feats[11] = cov1 / (63.0f * std * std);
        feats[12] = cov2 / (62.0f * std * std);
    } else {
        feats[11] = feats[12] = 0.0f;
    }

    float xmax = x[0], xmin = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] > xmax) xmax = x[i];
        if (x[i] < xmin) xmin = x[i];
    }
    feats[13] = xmax;
    feats[14] = xmin;
    feats[15] = xmax - xmin;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 16 || C != 2) { fprintf(stderr, "bad F or C\n"); return 3; }
    long expected = 12 + 4L * (F + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std  = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[16], standardized[16], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats);
        for (int j = 0; j < F; j++) {
            standardized[j] = (feats[j] - feat_mean[j]) / feat_std[j];
        }
        for (int c = 0; c < C; c++) {
            float acc = b[c];
            for (int j = 0; j < F; j++) acc += standardized[j] * W[j * C + c];
            scores[c] = acc;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```