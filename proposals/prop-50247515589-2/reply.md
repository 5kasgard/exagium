```hypothesis
Family: label-featlog (feature-based logistic regression).
Why: The 64-byte windows are quantized noisy sinusoids; anomalies (spikes, level shifts, frequency changes) produce distinct statistical signatures. Handcrafted features (moments, differences, autocorrelations) capture these patterns more efficiently than per-position embeddings, enabling a tiny linear model to exceed label-linear accuracy at a fraction of the inference cost.
Failure indicator: If dev accuracy does not surpass label-linear (or match it with <10% of the FLOPs), the feature set is inadequate for this anomaly type.
```

```python
"""Feature-based logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features: 12 handcrafted statistics from 64 samples (normalized bytes).
Trains binary logistic regression with L2 via Adam; tunes L2 on last 20% of train.in.
Exports: magic, n_features, feature means/stds, class weights[2][F], biases[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2_GRID, BATCH, MAX_EPOCHS = 1e-3, [1e-4, 1e-3, 1e-2, 1e-1], 64, 200
VAL_FRAC = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 12) float32 features."""
    n = X_bytes.shape[0]
    x = (X_bytes.astype(np.float32) - 127.5) / 127.5  # [-1, 1]
    feats = np.zeros((n, 12), np.float32)
    # 0: mean, 1: std, 2: min, 3: max, 4: range
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    feats[:, 2] = x.min(axis=1)
    feats[:, 3] = x.max(axis=1)
    feats[:, 4] = feats[:, 3] - feats[:, 2]
    # 5: mean abs 1st diff, 6: max abs 1st diff
    d1 = np.abs(np.diff(x, axis=1))
    feats[:, 5] = d1.mean(axis=1)
    feats[:, 6] = d1.max(axis=1)
    # 7: mean abs 2nd diff, 8: max abs 2nd diff
    d2 = np.abs(np.diff(x, n=2, axis=1))
    feats[:, 7] = d2.mean(axis=1)
    feats[:, 8] = d2.max(axis=1)
    # 9: autocorr lag1, 10: autocorr lag2
    x_norm = x - x.mean(axis=1, keepdims=True)
    denom = (x_norm ** 2).sum(axis=1) + 1e-8
    feats[:, 9] = (x_norm[:, :-1] * x_norm[:, 1:]).sum(axis=1) / denom
    feats[:, 10] = (x_norm[:, :-2] * x_norm[:, 2:]).sum(axis=1) / denom
    # 11: zero-crossing rate
    signs = np.sign(x)
    zc = (signs[:, :-1] * signs[:, 1:] < 0).sum(axis=1)
    feats[:, 11] = zc / 63.0
    return feats


def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def train_logreg(Z, y, C, l2, rng, epochs, batch):
    n, d = Z.shape
    W = rng.normal(0, 0.01, (C, d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            logits = z @ W.T + b
            probs = softmax(logits)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_W = (probs.T @ z) / len(yy) + l2 * W
            grad_b = probs.sum(axis=0) / len(yy)
            t += 1
            for param, grad, m, v in [(W, grad_W, mW, vW), (b, grad_b, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def accuracy(Z, y, W, b):
    logits = Z @ W.T + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    feats = extract_features(X_bytes)
    n = feats.shape[0]
    val_size = int(n * VAL_FRAC)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    # Normalize features on training set
    f_mean = feats[train_idx].mean(axis=0)
    f_std = feats[train_idx].std(axis=0) + 1e-8
    feats_norm = (feats - f_mean) / f_std

    # Grid search L2 on validation split
    best_l2, best_acc = None, -1
    for l2 in L2_GRID:
        W, b = train_logreg(feats_norm[train_idx], y[train_idx], C, l2, rng, MAX_EPOCHS, BATCH)
        acc = accuracy(feats_norm[val_idx], y[val_idx], W, b)
        if acc > best_acc:
            best_acc, best_l2 = acc, l2
            best_W, best_b = W.copy(), b.copy()

    # Retrain on all data with best L2
    W_final, b_final = train_logreg(feats_norm, y, C, best_l2, rng, MAX_EPOCHS, BATCH)

    # Export weights
    # Magic 0x46454154 ("FEAT"), n_features, 2 (classes), then f_mean, f_std, W[2][F], b[2]
    F = feats.shape[1]
    out = struct.pack("<4i", 0x46454154, F, C, 0)  # last int reserved
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W_final.astype("<f4").tobytes()
    out += b_final.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-based logistic regression inference: ./infer weights.bin in.rec N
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C != 2 || F != 12) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2 * F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 4);
    const float *f_std = f_mean + F;
    const float *W = f_std + F;
    const float *b = W + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Convert bytes to float [-1,1] */
        float samples[64];
        for (int j = 0; j < 64; j++) samples[j] = (xi[j] - 127.5f) / 127.5f;

        /* Feature extraction (must match train.py exactly) */
        float sum = 0, sum2 = 0, minv = 1e9, maxv = -1e9;
        for (int j = 0; j < 64; j++) {
            float v = samples[j];
            sum += v; sum2 += v*v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        feat[0] = mean;
        feat[1] = sqrtf(sum2 / 64.0f - mean*mean);
        feat[2] = minv;
        feat[3] = maxv;
        feat[4] = maxv - minv;

        float d1_sum = 0, d1_max = 0;
        for (int j = 0; j < 63; j++) {
            float d = fabsf(samples[j+1] - samples[j]);
            d1_sum += d; if (d > d1_max) d1_max = d;
        }
        feat[5] = d1_sum / 63.0f;
        feat[6] = d1_max;

        float d2_sum = 0, d2_max = 0;
        for (int j = 0; j < 62; j++) {
            float d = fabsf(samples[j+2] - 2*sample[j+1] + samples[j]);
            d2_sum += d; if (d > d2_max) d2_max = d;
        }
        feat[7] = d2_sum / 62.0f;
        feat[8] = d2_max;

        float ac1 = 0, ac2 = 0, denom = 0;
        for (int j = 0; j < 64; j++) {
            float v = samples[j] - mean;
            denom += v*v;
        }
        denom += 1e-8f;
        for (int j = 0; j < 63; j++) ac1 += (samples[j] - mean) * (samples[j+1] - mean);
        for (int j = 0; j < 62; j++) ac2 += (samples[j] - mean) * (samples[j+2] - mean);
        feat[9] = ac1 / denom;
        feat[10] = ac2 / denom;

        int zc = 0;
        for (int j = 0; j < 63; j++)
            if ((samples[j] >= 0) != (samples[j+1] >= 0)) zc++;
        feat[11] = zc / 63.0f;

        /* Normalize */
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];

        /* Linear scores */
        score[0] = b[0]; score[1] = b[1];
        for (int j = 0; j < F; j++) {
            score[0] += feat[j] * W[j];
            score[1] += feat[j] * W[F + j];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```