```hypothesis
Family: label-stat. Anomalies in quantized sinusoids (spike, level shift, frequency change) alter window statistics: mean, variance, range, derivative extremes, autocorrelation. A linear classifier on 10 handcrafted statistical features captures these non-linear patterns more efficiently than per-byte linear weights, yielding higher accuracy with ~10x fewer parameters and faster inference. Failure would show no dev accuracy gain over label-linear, or inference cost not lower.
```

```python
"""label-stat: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 3e-3, 1e-4, 64, 200
VAL_FRACTION = 0.2  # last 20% for tuning split
MAGIC = 0x53544154  # "STAT"
N_FEAT = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    f[:, 0] = x.mean(axis=1)                       # mean
    f[:, 1] = x.std(axis=1)                        # std (population)
    f[:, 2] = x.max(axis=1)                        # max
    f[:, 3] = x.min(axis=1)                        # min
    f[:, 4] = f[:, 2] - f[:, 3]                    # range
    d1 = np.abs(np.diff(x, axis=1))                # (n, 63)
    f[:, 5] = d1.mean(axis=1)                      # mean |diff1|
    f[:, 6] = d1.max(axis=1)                       # max |diff1|
    d2 = np.abs(np.diff(x, n=2, axis=1))           # (n, 62)
    f[:, 7] = d2.mean(axis=1)                      # mean |diff2|
    # autocorr1
    xc = x - f[:, 0:1]
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (f[:, 1] ** 2) * 63.0
    f[:, 8] = np.where(den > 0, num / den, 0.0)
    # spike count (bytes >200 or <55)
    f[:, 9] = ((x > 200) | (x < 55)).sum(axis=1).astype(np.float32)
    return f


def train_logreg(F, y, C, rng, epochs):
    n, k = F.shape
    W = np.zeros((k, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = F[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            t += 1
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    return W, b


def accuracy(F, y, W, b):
    logits = F @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    val_split = int(n * (1 - VAL_FRACTION))
    rng = np.random.default_rng(SEED)

    # compute features on all data
    F_all = compute_features(X)
    # normalize using training split statistics
    mean = F_all[:val_split].mean(axis=0)
    std = F_all[:val_split].std(axis=0)
    std[std == 0] = 1.0
    F_norm = (F_all - mean) / std

    # train on first split, validate on second
    F_tr, y_tr = F_norm[:val_split], y[:val_split]
    F_val, y_val = F_norm[val_split:], y[val_split:]

    best_acc, best_epoch, best_W, best_b = -1, 0, None, None
    # train incrementally, evaluate each epoch
    W = np.zeros((N_FEAT, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(y_tr))
        for s in range(0, len(y_tr), BATCH):
            idx = order[s:s + BATCH]
            z, yy = F_tr[idx], y_tr[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            t += 1
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)
        acc = accuracy(F_val, y_val, W, b)
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch
            best_W, best_b = W.copy(), b.copy()

    # retrain on all data for best_epoch epochs
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    W, b = train_logreg(F_norm, y, C, rng, best_epoch)

    # write weights.bin
    out = struct.pack("<2i", MAGIC, N_FEAT)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W[:, 1].astype("<f4").tobytes()  # weight for class 1 (class 0 is reference)
    out += struct.pack("<f", float(b[1] - b[0]))  # bias difference
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-stat inference: ./infer weights.bin in.rec N */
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

static void compute_features(const unsigned char *x, float *feat, const float *mean, const float *std) {
    float sum = 0.0f, sum2 = 0.0f;
    float maxv = -1e9f, minv = 1e9f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
        if (v > maxv) maxv = v;
        if (v < minv) minv = v;
    }
    float mean_x = sum / 64.0f;
    float std_x = sqrtf(sum2 / 64.0f - mean_x * mean_x);
    if (std_x < 1e-6f) std_x = 1.0f;

    float mean_d1 = 0.0f, max_d1 = 0.0f;
    float mean_d2 = 0.0f;
    float ac_num = 0.0f;
    int spike_cnt = 0;
    float prev = (float)x[0];
    float prev2 = 0.0f;
    for (int i = 1; i < 64; i++) {
        float cur = (float)x[i];
        float d1 = fabsf(cur - prev);
        mean_d1 += d1;
        if (d1 > max_d1) max_d1 = d1;
        ac_num += (prev - mean_x) * (cur - mean_x);
        if (cur > 200.0f || cur < 55.0f) spike_cnt++;
        if (i >= 2) {
            float d2 = fabsf(cur - 2.0f * prev + prev2);
            mean_d2 += d2;
        }
        prev2 = prev;
        prev = cur;
    }
    mean_d1 /= 63.0f;
    mean_d2 /= 62.0f;
    float ac_den = std_x * std_x * 63.0f;
    float ac1 = (ac_den > 0.0f) ? ac_num / ac_den : 0.0f;

    feat[0] = (mean_x - mean[0]) / std[0];
    feat[1] = (std_x - mean[1]) / std[1];
    feat[2] = (maxv - mean[2]) / std[2];
    feat[3] = (minv - mean[3]) / std[3];
    feat[4] = ((maxv - minv) - mean[4]) / std[4];
    feat[5] = (mean_d1 - mean[5]) / std[5];
    feat[6] = (max_d1 - mean[6]) / std[6];
    feat[7] = (mean_d2 - mean[7]) / std[7];
    feat[8] = (ac1 - mean[8]) / std[8];
    feat[9] = ((float)spike_cnt - mean[9]) / std[9];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 8 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1];
    if (nfeat != 10) { fprintf(stderr, "unexpected nfeat %d\n", nfeat); return 3; }
    long expected = 8 + 4L * nfeat * 3 + 4;  // magic, nfeat, mean, std, weight, bias
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *mean = (const float *)(hd + 2);
    const float *std = mean + nfeat;
    const float *weight = std + nfeat;
    const float *bias = weight + nfeat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat, mean, std);
        float score = bias[0];
        for (int j = 0; j < nfeat; j++) score += feat[j] * weight[j];
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```